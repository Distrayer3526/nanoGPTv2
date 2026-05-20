"""
model.py — nanoGPTv2 model definition.

Implements a GPT language model with configurable architectural choices:
  - Positional embeddings: learned or RoPE (base=10,000)
  - MLP activation: GELU, ReLU², or SwiGLU
  - Attention: standard multi-head, GQA, with optional QK-Norm
  - Normalization: LayerNorm for ln_1/ln_2/ln_f; RMSNorm for QK-Norm

padded_vocab_size = 50304 is used internally throughout; logits are sliced
to 50257 only in eval-wrapper forwards (load_model / from_config).

Tasks: 3 (model architecture) + 16 (load_model for contest evaluate.py).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMS normalization without learnable scale.

    Used for QK-Norm: normalizes Q and K to unit RMS before computing
    attention scores. Prevents attention logit growth in deep networks.
    No learnable parameters — purely a structural constraint.

    Formula: x / sqrt(mean(x^2) + eps)
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        """Initialize RMSNorm.

        Args:
            dim: Feature dimension (used for shape assertions only).
            eps: Small constant for numerical stability.
        """
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize x to unit RMS.

        Args:
            x: Input tensor of any shape.

        Returns:
            Tensor of the same shape as x, normalized to unit RMS.
        """
        # Compute RMS over the last dimension and normalize.
        # keepdim=True preserves broadcasting shape.
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms


# ---------------------------------------------------------------------------
# RotaryEmbedding (RoPE)
# ---------------------------------------------------------------------------


class RotaryEmbedding(nn.Module):
    """Rotary positional embedding (RoPE).

    Base frequency: 10,000 (as specified in CLAUDE.md).
    Precomputes cos/sin tables up to max_seq_len at construction time.
    Tables are registered as non-parameter buffers so they move with the
    model's device automatically.

    Applied to Q and K tensors (shape B, n_head, T, head_dim) before
    computing attention scores.

    Reference: "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    (Su et al., 2021).
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        base: int = 10_000,
    ) -> None:
        """Precompute and cache cos/sin tables.

        Args:
            head_dim: Dimensionality of each attention head.
            max_seq_len: Maximum sequence length to precompute tables for.
            base: RoPE base frequency (10,000 per CLAUDE.md).
        """
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.base = base

        # Compute per-dimension frequencies:
        # theta_i = 1 / (base ^ (2i / head_dim))  for i = 0 .. head_dim//2 - 1
        # Shape: (head_dim // 2,)
        half = head_dim // 2
        i = torch.arange(half, dtype=torch.float32)
        theta = 1.0 / (base ** (2.0 * i / head_dim))  # (half,)

        # Outer product: positions × frequencies → (max_seq_len, half)
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, theta)  # (T, half)

        # Concatenate to cover full head_dim: (T, head_dim)
        freqs_full = torch.cat([freqs, freqs], dim=-1)

        # Expand to (1, 1, T, head_dim) for broadcasting over (B, n_head, T, head_dim)
        cos_cached = freqs_full.cos().unsqueeze(0).unsqueeze(0)
        sin_cached = freqs_full.sin().unsqueeze(0).unsqueeze(0)

        # Register as buffers (not parameters): travel with .to(device) automatically
        self.register_buffer("cos_cached", cos_cached)
        self.register_buffer("sin_cached", sin_cached)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate the second half of the last dimension into the first half.

        Standard "rotate_half" trick used in RoPE: splits x into (x1, x2) and
        returns (-x2, x1), enabling the rotation without explicit 2×2 matrix ops.

        Args:
            x: Tensor of shape (..., head_dim).

        Returns:
            Rotated tensor of the same shape.
        """
        half = x.shape[-1] // 2
        x1 = x[..., :half]   # first half
        x2 = x[..., half:]   # second half
        return torch.cat([-x2, x1], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply RoPE to x.

        Args:
            x: Tensor of shape (B, n_head, T, head_dim).
            positions: Optional 1-D LongTensor of position indices (length T).
                       If None, uses 0 .. T-1.

        Returns:
            Tensor of the same shape with rotary embeddings applied.
        """
        T = x.shape[2]

        if positions is None:
            # Slice cached tables to the actual sequence length
            cos = self.cos_cached[:, :, :T, :]  # (1, 1, T, head_dim)
            sin = self.sin_cached[:, :, :T, :]
        else:
            # Index specific positions (e.g. during generation)
            cos = self.cos_cached[:, :, positions, :]
            sin = self.sin_cached[:, :, positions, :]

        # Apply rotation: x*cos + rotate_half(x)*sin
        return x * cos + self._rotate_half(x) * sin


# ---------------------------------------------------------------------------
# CausalSelfAttention
# ---------------------------------------------------------------------------


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional GQA, QK-Norm, and RoPE.

    For standard attention (n_kv_head == n_head):
        A single c_attn: Linear(n_embd, 3*n_embd, bias=True) projects Q, K, V.

    For GQA (n_kv_head < n_head):
        c_attn: Linear(n_embd, n_head*head_dim + 2*n_kv_head*head_dim, bias=True).
        KV heads are expanded via repeat_interleave to match the query head count.

    Attention is computed via F.scaled_dot_product_attention (FlashAttention when
    available, which it is on RTX 4050 with CUDA 13.0).

    QK-Norm: RMSNorm applied to Q and K after reshaping to head form, before RoPE.
    """

    def __init__(self, config: dict, block_idx: int = 0) -> None:
        """Initialize attention module from config dict.

        Args:
            config: RunConfig dict. Relevant keys:
                n_embd, n_head, n_kv_head, use_qk_norm, pos_emb_type,
                seq_len, dropout, bias, use_value_residual.
            block_idx: Zero-based index of the transformer block this attention
                module belongs to. Used for value residual (block 0 exports V;
                later blocks blend with block-0 V).
        """
        super().__init__()

        self.n_head = config["n_head"]
        self.n_kv_head = config["n_kv_head"]
        self.n_embd = config["n_embd"]
        self.head_dim = config["n_embd"] // config["n_head"]
        self.use_qk_norm = config["use_qk_norm"]
        self.pos_emb_type = config["pos_emb_type"]
        self.dropout = config["dropout"]
        self.block_idx = block_idx
        self.use_value_residual = config.get("use_value_residual", False)

        # bias=True is the default (backward-compatible); set False to drop biases
        # from c_attn and c_proj (lm_head is already bias-free, LayerNorm unchanged).
        use_bias = config.get("bias", True)

        # Validate head divisibility
        assert self.n_embd % self.n_head == 0, (
            f"n_embd={self.n_embd} must be divisible by n_head={self.n_head}"
        )
        assert self.n_head % self.n_kv_head == 0, (
            f"n_head={self.n_head} must be divisible by n_kv_head={self.n_kv_head}"
        )

        self.gqa = self.n_kv_head < self.n_head

        if not self.gqa:
            # Standard MHA: single projection for Q, K, V
            self.c_attn = nn.Linear(self.n_embd, 3 * self.n_embd, bias=use_bias)
        else:
            # GQA: Q gets n_head heads, K/V get n_kv_head heads each
            kv_dim = 2 * self.n_kv_head * self.head_dim
            q_dim = self.n_head * self.head_dim  # same as n_embd
            self.c_attn = nn.Linear(self.n_embd, q_dim + kv_dim, bias=use_bias)

        # Output projection
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=use_bias)
        self.c_proj._is_residual_proj = True  # scaled init

        # Optional QK-Norm (RMSNorm on Q and K, no learnable scale)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

        # Optional RoPE
        if self.pos_emb_type == "rope":
            self.rope = RotaryEmbedding(
                head_dim=self.head_dim,
                max_seq_len=config["seq_len"] * 2,  # extra room for generation
                base=10_000,
            )

        # Value residual lambdas: only for blocks beyond block 0.
        # lambda1 (init 0.0) blends block-0 V; lambda2 (init 1.0) weights own V.
        # Zero-init of lambda1 makes start of training identical to no residual.
        if self.use_value_residual and block_idx > 0:
            self.v_lambda1 = nn.Parameter(torch.zeros(1))
            self.v_lambda2 = nn.Parameter(torch.ones(1))

    def forward(
        self,
        x: torch.Tensor,
        v0_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute causal self-attention.

        Args:
            x: Input tensor of shape (B, T, n_embd).
            v0_residual: When use_value_residual=True, the pre-reshape V tensor
                exported from block 0 (shape (B, T, n_kv_head*head_dim) or
                (B, T, n_embd)). None for block 0 itself, or when the feature
                is disabled.

        Returns:
            When use_value_residual=False (default):
                torch.Tensor of shape (B, T, n_embd).
            When use_value_residual=True:
                tuple[torch.Tensor, Optional[torch.Tensor]] — the attention
                output and V to export (non-None only for block 0).
        """
        B, T, C = x.shape  # batch, sequence length, n_embd

        if not self.gqa:
            # Standard MHA: split combined QKV projection
            qkv = self.c_attn(x)  # (B, T, 3*n_embd)
            q, k, v = qkv.split(self.n_embd, dim=2)
            # v is (B, T, n_embd) at this point (pre-reshape)

            # Value residual: blend with block-0 V before head reshape
            if self.use_value_residual:
                if v0_residual is None:
                    # Block 0: export V for downstream blocks
                    v_to_export: Optional[torch.Tensor] = v
                else:
                    # Block 1+: blend own V with block-0 V
                    v = self.v_lambda1 * v0_residual + self.v_lambda2 * v
                    v_to_export = None

            # Reshape to (B, n_head, T, head_dim)
            q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        else:
            # GQA: separate Q and KV projections packed into one Linear
            q_dim = self.n_head * self.head_dim
            attn_out = self.c_attn(x)  # (B, T, q_dim + 2*n_kv_head*head_dim)
            q_all = attn_out[:, :, :q_dim]           # (B, T, n_head*head_dim)
            kv_all = attn_out[:, :, q_dim:]          # (B, T, 2*n_kv_head*head_dim)

            # Reshape Q to (B, n_head, T, head_dim)
            q = q_all.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

            # Split KV — v is (B, T, n_kv_head*head_dim) at this point (pre-reshape)
            k, v = kv_all.split(self.n_kv_head * self.head_dim, dim=2)

            # Value residual: blend with block-0 V before head reshape
            if self.use_value_residual:
                if v0_residual is None:
                    # Block 0: export V for downstream blocks
                    v_to_export = v
                else:
                    # Block 1+: blend own V with block-0 V
                    v = self.v_lambda1 * v0_residual + self.v_lambda2 * v
                    v_to_export = None

            k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)

            # Expand KV heads to match Q head count via broadcast+copy.
            # .contiguous() ensures standard tensor strides so that
            # F.scaled_dot_product_attention selects the Efficient Attention
            # backend instead of falling back to Math (which materializes the
            # full (B, H, S, S) attention matrix and consumes ~2 GB on 16 layers).
            # NOTE: expand+reshape is used instead of repeat_interleave to avoid
            # a CUDA gather kernel that triggers nvlddmkm Event 153 (illegal memory
            # access) on RTX 4050 / CUDA 13.0 with these specific tensor shapes.
            # The two approaches are mathematically identical.
            repeat = self.n_head // self.n_kv_head
            # GQA: expand KV heads via broadcast+copy, avoiding repeat_interleave kernel
            k = k.unsqueeze(2).expand(-1, -1, repeat, -1, -1)
            k = k.reshape(B, self.n_head, T, self.head_dim).contiguous()
            v = v.unsqueeze(2).expand(-1, -1, repeat, -1, -1)
            v = v.reshape(B, self.n_head, T, self.head_dim).contiguous()

        # Optional QK-Norm: normalize Q and K to unit RMS before attention scores.
        # Applied after head reshaping, before RoPE (order per original QK-Norm paper).
        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Optional RoPE: apply rotary positional embedding to Q and K
        if self.pos_emb_type == "rope":
            q = self.rope(q)
            k = self.rope(k)

        # Flash / SDPA attention (causal mask applied internally)
        dropout_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
        )  # (B, n_head, T, head_dim)

        # Merge heads: (B, n_head, T, head_dim) → (B, T, n_embd)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # Output projection
        out = self.c_proj(y)

        if self.use_value_residual:
            return out, v_to_export
        return out


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """Feed-forward MLP with configurable activation.

    Supports three activation variants:
      'gelu':   Standard GELU activation.     hidden_dim = 4 * n_embd = 2048
      'relu2':  Squared ReLU (relu(x)^2).     hidden_dim = 4 * n_embd = 2048
      'swiglu': SwiGLU gated activation.      hidden_dim = 1368
                (nearest multiple of 8 ≥ 8/3 * 512 = 1365.33 → 1368)

    SwiGLU uses two parallel up-projections (gate and value) followed by
    element-wise gating: down(silu(gate(x)) * up(x)).
    """

    # SwiGLU hidden dim: nearest multiple of 8 above 8/3 * n_embd (for n_embd=512).
    # We compute this dynamically to support other embedding sizes in principle.
    _SWIGLU_FACTOR: float = 8.0 / 3.0

    def __init__(self, config: dict) -> None:
        """Initialize MLP.

        Args:
            config: RunConfig dict. Relevant keys: n_embd, mlp_type, dropout, bias.
        """
        super().__init__()

        self.mlp_type = config["mlp_type"]
        n_embd = config["n_embd"]
        self.dropout = nn.Dropout(config["dropout"])

        # bias=True is the default (backward-compatible); set False to drop biases
        # from all MLP linear layers (lm_head is already bias-free, LayerNorm unchanged).
        use_bias = config.get("bias", True)

        if self.mlp_type in ("gelu", "relu2"):
            # Standard 4× expansion
            hidden_dim = 4 * n_embd
            self.c_fc = nn.Linear(n_embd, hidden_dim, bias=use_bias)
            self.c_proj_mlp = nn.Linear(hidden_dim, n_embd, bias=use_bias)
            self.c_proj_mlp._is_residual_proj = True  # scaled init

        elif self.mlp_type == "swiglu":
            # SwiGLU: nearest multiple of 8 above 8/3 * n_embd
            raw = self._SWIGLU_FACTOR * n_embd
            hidden_dim = int(math.ceil(raw / 8) * 8)
            # Two parallel input projections (gate path and value path)
            self.gate = nn.Linear(n_embd, hidden_dim, bias=use_bias)
            self.up = nn.Linear(n_embd, hidden_dim, bias=use_bias)
            self.down = nn.Linear(hidden_dim, n_embd, bias=use_bias)
            self.down._is_residual_proj = True  # scaled init

        else:
            raise ValueError(
                f"Unknown mlp_type={self.mlp_type!r}. "
                "Expected one of: 'gelu', 'relu2', 'swiglu'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply MLP to input.

        Args:
            x: Tensor of shape (B, T, n_embd).

        Returns:
            Tensor of shape (B, T, n_embd).
        """
        if self.mlp_type == "gelu":
            return self.dropout(self.c_proj_mlp(F.gelu(self.c_fc(x))))

        elif self.mlp_type == "relu2":
            # Squared ReLU — empirically stronger sparsification than plain ReLU
            return self.dropout(self.c_proj_mlp(F.relu(self.c_fc(x)).pow(2)))

        else:  # swiglu
            # SwiGLU: silu(gate) ⊙ up, then project down
            return self.dropout(self.down(F.silu(self.gate(x)) * self.up(x)))


# ---------------------------------------------------------------------------
# Block
# ---------------------------------------------------------------------------


class Block(nn.Module):
    """Pre-norm transformer block.

    Layout: LayerNorm → Attention → residual, LayerNorm → MLP → residual.
    Pre-norm (apply norm before the sub-layer) is the modern default and
    enables training without warmup in some configurations.
    """

    def __init__(self, config: dict, block_idx: int = 0) -> None:
        """Initialize transformer block.

        Args:
            config: RunConfig dict passed through to sub-modules. Relevant keys
                include use_value_residual and use_unet_skip in addition to the
                standard architecture keys.
            block_idx: Zero-based index of this block within the model. Used to
                determine U-Net encoder/decoder role and to pass to attention for
                value residual.
        """
        super().__init__()
        n_embd = config["n_embd"]
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(config, block_idx=block_idx)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(config)

        # U-Net skip connection: decoder blocks (index >= n_layer // 2) get a
        # learnable scalar alpha. Zero-init ensures training starts without skip
        # contribution — identical to a standard transformer at initialization.
        n_layer = config["n_layer"]
        use_unet_skip = config.get("use_unet_skip", False)
        is_decoder = use_unet_skip and (block_idx >= (n_layer + 1) // 2)
        if is_decoder:
            self.skip_alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        v0_residual: Optional[torch.Tensor] = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply pre-norm attention and MLP with residual connections.

        Args:
            x: Tensor of shape (B, T, n_embd).
            v0_residual: Value tensor exported from block 0 when
                use_value_residual=True; None otherwise.

        Returns:
            When use_value_residual=False (default):
                torch.Tensor of shape (B, T, n_embd).
            When use_value_residual=True:
                tuple[torch.Tensor, Optional[torch.Tensor]] — block output and
                V to propagate (non-None only from block 0).
        """
        if self.attn.use_value_residual:
            # Value residual path: attention returns (output, v_to_export)
            attn_out, v_exported = self.attn(self.ln_1(x), v0_residual=v0_residual)
            x = x + attn_out
            # Pre-norm MLP residual
            x = x + self.mlp(self.ln_2(x))
            return x, v_exported
        else:
            # Standard path (default): single tensor in/out
            # Pre-norm attention residual
            x = x + self.attn(self.ln_1(x))
            # Pre-norm MLP residual
            x = x + self.mlp(self.ln_2(x))
            return x


# ---------------------------------------------------------------------------
# Eval Wrappers
# ---------------------------------------------------------------------------


class _EvalWrapper(nn.Module):
    """Wraps GPT for evaluation; forward() returns (logits[:,:,:50257], None).

    Used by GPT.from_config() to satisfy the eval harness contract:
    logits are sliced from padded_vocab_size=50304 to vocab_size=50257.
    param count delegation ensures optimizer and counting code sees the
    correct underlying parameters.
    """

    def __init__(self, gpt: "GPT") -> None:
        """Wrap a GPT instance.

        Args:
            gpt: Trained GPT model in eval mode.
        """
        super().__init__()
        self._gpt = gpt

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Run forward pass and slice logits to true vocab size.

        Args:
            idx: LongTensor (B, T).

        Returns:
            (logits (B, T, 50257), None)
        """
        logits, _ = self._gpt(idx)
        return logits[:, :, :50257], None

    def parameters(self, recurse: bool = True):
        """Delegate parameter iteration to underlying GPT.

        Args:
            recurse: Whether to recurse into sub-modules.

        Returns:
            Iterator over GPT parameters.
        """
        return self._gpt.parameters(recurse=recurse)

    def named_parameters(self, *args, **kwargs):
        """Delegate named_parameters to underlying GPT.

        Returns:
            Iterator over (name, parameter) pairs from the GPT.
        """
        return self._gpt.named_parameters(*args, **kwargs)


class _ContestWrapper(nn.Module):
    """Contest eval wrapper; forward() returns just logits[:,:,:50257] (no tuple).

    This is what contest evaluate.py expects:
        model(input_ids) -> logits  (B, T, 50257)
    Returned by load_model() for direct contest evaluation.
    """

    def __init__(self, gpt: "GPT") -> None:
        """Wrap a GPT instance.

        Args:
            gpt: Trained GPT model in eval mode.
        """
        super().__init__()
        self._gpt = gpt

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Run forward pass and return sliced logits (no tuple).

        Args:
            idx: LongTensor (B, T).

        Returns:
            FloatTensor (B, T, 50257).
        """
        logits, _ = self._gpt(idx)
        return logits[:, :, :50257]


# ---------------------------------------------------------------------------
# GPT
# ---------------------------------------------------------------------------


class GPT(nn.Module):
    """GPT language model.

    Uses padded_vocab_size=50304 internally for GPU-friendly embedding alignment
    (50304 = 2^6 × 786 — divisible by 64, avoiding bank conflicts on A100/H100/RTX).
    forward() returns logits of shape (B, T, 50304).

    Use from_config() for evaluation: returns _EvalWrapper with logits[:,:,:50257].
    Use load_model() for contest evaluation: returns _ContestWrapper (no tuple).
    """

    def __init__(self, config: dict) -> None:
        """Initialize GPT from a RunConfig dict.

        Args:
            config: RunConfig dict. Must contain:
                n_layer, n_embd, n_head, n_kv_head, mlp_type, pos_emb_type,
                use_qk_norm, seq_len, vocab_size, padded_vocab_size, dropout.
        """
        super().__init__()
        self.config = config

        n_embd = config["n_embd"]
        n_layer = config["n_layer"]
        padded_vocab_size = config["padded_vocab_size"]
        seq_len = config["seq_len"]
        dropout = config["dropout"]
        pos_emb_type = config["pos_emb_type"]

        # Build the transformer sub-module dict.
        # wpe is only registered when using learned positional embeddings;
        # with RoPE, position info is injected inside each attention layer.
        transformer_modules: dict[str, nn.Module] = {
            "wte": nn.Embedding(padded_vocab_size, n_embd),
            "drop": nn.Dropout(dropout),
            "h": nn.ModuleList([Block(config, block_idx=i) for i in range(n_layer)]),
            "ln_f": nn.LayerNorm(n_embd),
        }

        if pos_emb_type == "learned":
            transformer_modules["wpe"] = nn.Embedding(seq_len, n_embd)

        self.transformer = nn.ModuleDict(transformer_modules)

        # Language model head: unembedding matrix (no bias).
        self.lm_head = nn.Linear(n_embd, padded_vocab_size, bias=False)
        if config.get("tie_embeddings", False):
            self.lm_head.weight = self.transformer.wte.weight

        # Gradient checkpointing: recompute activations during backward instead of
        # storing them, cutting peak activation memory ~50% at ~1.33× FLOPs cost.
        # Required for the GQA run (n_layer=16) which exhausts 6 GB VRAM otherwise.
        self.gradient_checkpointing: bool = bool(config.get("gradient_checkpointing", False))

        # Apply weight initialisation to all sub-modules.
        self.apply(self._init_weights)

    def _init_weights(self, module: torch.nn.Module) -> None:
        """Apply GPT-style weight initialisation to a single module.

        Called via ``self.apply(self._init_weights)`` at the end of ``__init__``.
        Linear and Embedding weights are drawn from N(0, 0.02); residual
        projection weights (c_proj in attention and MLP) are additionally scaled
        by 1/sqrt(2 * n_layer) to keep residual-stream variance stable at depth.

        Args:
            module: The sub-module to initialise.
        """
        if isinstance(module, torch.nn.Linear):
            std = 0.02
            # Residual projections are scaled down to prevent variance explosion
            # with depth (same rule as in the original GPT-2 paper).
            if hasattr(module, "_is_residual_proj"):
                std *= (2 * self.config["n_layer"]) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, torch.nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]:
        """Forward pass through the full GPT model.

        Args:
            idx: LongTensor of shape (B, T) with token IDs in [0, vocab_size).

        Returns:
            (logits, None) where logits is FloatTensor (B, T, padded_vocab_size=50304).
            The None is a placeholder for compatibility with loss-computing callers
            (train.py computes cross-entropy externally).
        """
        B, T = idx.shape
        device = idx.device

        # Token embeddings: (B, T, n_embd)
        tok_emb = self.transformer.wte(idx)

        if self.config["pos_emb_type"] == "learned":
            # Absolute learned positional embeddings (GPT-2 style)
            pos = torch.arange(T, device=device)           # (T,)
            pos_emb = self.transformer.wpe(pos)            # (T, n_embd)
            x = tok_emb + pos_emb
        else:
            # RoPE: positional info applied inside each attention head
            x = tok_emb

        x = self.transformer.drop(x)

        # Feature flags for new architectural options
        use_value_residual = self.config.get("use_value_residual", False)
        use_unet_skip = self.config.get("use_unet_skip", False)
        n_layer = self.config["n_layer"]

        # U-Net: accumulate encoder block outputs to pop for decoder blocks
        encoder_skips: list[torch.Tensor] = []
        # Value residual: carry block-0 V forward through all blocks
        v0: Optional[torch.Tensor] = None

        # Pass through transformer blocks.
        # When gradient_checkpointing is enabled (training only), recompute activations
        # during backward to avoid storing them — required for n_layer=16 (GQA run) on 6 GB VRAM.
        for i, block in enumerate(self.transformer.h):
            # U-Net: inject skip connection for decoder blocks (index >= (n_layer + 1) // 2)
            if use_unet_skip and i >= (n_layer + 1) // 2:
                skip = encoder_skips.pop()
                x_in = x + block.skip_alpha * skip
            else:
                x_in = x

            if use_value_residual:
                # Value residual path: block returns (output, v_to_export)
                v0_residual_arg: Optional[torch.Tensor] = v0
                if self.gradient_checkpointing and self.training:
                    result = checkpoint(block, x_in, v0_residual_arg, use_reentrant=False)
                else:
                    result = block(x_in, v0_residual=v0_residual_arg)
                x, v_exported = result
                if v_exported is not None:
                    v0 = v_exported
            else:
                # Standard path (default): no tuple, no new allocations
                if self.gradient_checkpointing and self.training:
                    x = checkpoint(block, x_in, use_reentrant=False)
                else:
                    x = block(x_in)

            # U-Net: push encoder block output onto the skip stack
            if use_unet_skip and i < n_layer // 2:
                encoder_skips.append(x)

        x = self.transformer.ln_f(x)

        # Project to vocabulary size
        logits = self.lm_head(x)  # (B, T, padded_vocab_size)

        # Optional logit soft-cap (e.g. Gemma-style): tanh(logits/cap)*cap
        # Keeps logit magnitudes bounded, which can stabilise training.
        cap = self.config.get("logit_softcap", 0.0)
        if cap > 0.0:
            logits = torch.tanh(logits / cap) * cap

        return logits, None

    @classmethod
    def from_config(cls, run_name: str) -> _EvalWrapper:
        """Load config by run_name and return an eval-mode wrapper.

        Searches configs.exploration_runs.EXPLORATION_RUNS first, then
        configs.ablation_runs.ABLATION_RUNS. Raises ValueError if not found.

        Args:
            run_name: Unique run identifier (e.g. 'stage1_baseline').

        Returns:
            _EvalWrapper wrapping a freshly initialized GPT in eval mode.
            forward() returns (logits[:,:,:50257], None).

        Raises:
            ValueError: If run_name is not found in either config list.
        """
        # Lazy imports to avoid circular dependency at module load time
        from configs.ablation_runs import ABLATION_RUNS
        from configs.exploration_runs import EXPLORATION_RUNS

        config: Optional[dict] = None
        for cfg in EXPLORATION_RUNS + ABLATION_RUNS:
            if cfg["run_name"] == run_name:
                config = cfg
                break

        if config is None:
            raise ValueError(
                f"run_name={run_name!r} not found in EXPLORATION_RUNS or ABLATION_RUNS."
            )

        gpt = cls(config)
        gpt.eval()
        return _EvalWrapper(gpt)


# ---------------------------------------------------------------------------
# load_model — Task 16 (contest evaluate.py interface)
# ---------------------------------------------------------------------------


def load_model(checkpoint_path: str, device: str) -> nn.Module:
    """Load a trained model from a checkpoint file.

    Signature matches what contest evaluate.py expects:
        load_model(checkpoint_path: str, device: str) -> nn.Module

    The returned model:
      - Is in eval mode.
      - forward() accepts LongTensor (B, T) and returns FloatTensor (B, T, 50257).
      - No tuple return (contest evaluate.py calls model(input_ids) directly).

    Checkpoint format (written by train.py):
        {
            'model_state_dict': ...,
            'config': <RunConfig dict>,
            ...
        }

    Args:
        checkpoint_path: Path to checkpoint.pt file (str for contest compatibility).
        device: Target device string, e.g. 'cuda' or 'cpu'.

    Returns:
        _ContestWrapper wrapping the loaded GPT, already on *device* in eval mode.
    """
    path = Path(checkpoint_path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    gpt = GPT(config)
    gpt.load_state_dict(checkpoint["model_state_dict"])
    gpt.eval()
    gpt.to(device)
    return _ContestWrapper(gpt)
