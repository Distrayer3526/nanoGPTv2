---
title: model
type: module
source_files: model.py
last_updated: 2026-05-20
---

# model.py

nanoGPTv2 model definition. Implements a GPT language model with configurable architecture choices: learned vs RoPE positional embeddings, GELU/ReLU²/SwiGLU MLP activations, standard multi-head or grouped-query attention, optional QK-Norm, and optional weight tying between the token embedding and the output projection.

## Key Design: Vocab Size Padding

`padded_vocab_size = 50304` is used internally throughout (GPU-friendly alignment: divisible by 64). Logits are sliced to `vocab_size = 50257` only at the eval-wrapper boundary — never inside the model itself.

| Entry point       | Returns                           | Logit size |
|-------------------|-----------------------------------|------------|
| `GPT.forward()`   | `(logits, None)` tuple            | 50304      |
| `GPT.from_config()` → `_EvalWrapper` | `(logits, None)` tuple | 50257 |
| `load_model()` → `_ContestWrapper` | `logits` tensor only | 50257 |

## `RMSNorm`

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

RMS normalization **without** learnable scale. Used exclusively for QK-Norm — normalizes Q and K to unit RMS before computing attention scores. Formula: `x / sqrt(mean(x²) + eps)`. No parameters.

## `RotaryEmbedding`

```python
class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        base: int = 10_000,
    ) -> None: ...
    def forward(self, x: torch.Tensor, positions: Optional[torch.Tensor] = None) -> torch.Tensor: ...
```

Rotary positional embedding (RoPE) with base frequency 10,000. Precomputes cos/sin tables of shape `(1, 1, max_seq_len, head_dim)` at construction and registers them as non-parameter buffers (travel with `.to(device)` automatically). Applied to Q and K tensors of shape `(B, n_head, T, head_dim)`. `max_seq_len` is set to `config["seq_len"] * 2` in `CausalSelfAttention` for generation headroom.

## `CausalSelfAttention`

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, config: dict) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Multi-head causal self-attention. Config keys used: `n_embd`, `n_head`, `n_kv_head`, `use_qk_norm`, `pos_emb_type`, `seq_len`, `dropout`.

**Standard MHA** (`n_kv_head == n_head`): single `c_attn: Linear(n_embd, 3*n_embd)`.

**GQA** (`n_kv_head < n_head`): `c_attn: Linear(n_embd, n_head*head_dim + 2*n_kv_head*head_dim)`. KV heads are expanded to match query head count via `repeat_interleave`. GQA run uses `n_layer=16, n_kv_head=4`.

Operation order:
1. Project input to Q, K, V and reshape to head form `(B, n_head, T, head_dim)`
2. **QK-Norm** (if `use_qk_norm`): apply `RMSNorm` to Q and K — before RoPE
3. **RoPE** (if `pos_emb_type == "rope"`): apply rotary embeddings to Q and K
4. `F.scaled_dot_product_attention` with `is_causal=True` (uses FlashAttention when available)
5. Merge heads and apply output projection `c_proj`

## `MLP`

```python
class MLP(nn.Module):
    def __init__(self, config: dict) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Feed-forward MLP with configurable `mlp_type`:

| `mlp_type` | Activation          | Hidden dim                                      | Parameters                       |
|------------|---------------------|-------------------------------------------------|----------------------------------|
| `"gelu"`   | `F.gelu`            | `4 * n_embd` = 2048                            | `c_fc`, `c_proj_mlp`             |
| `"relu2"`  | `F.relu(x).pow(2)` | `4 * n_embd` = 2048                            | `c_fc`, `c_proj_mlp`             |
| `"swiglu"` | `F.silu(gate) * up` | 1368 (nearest multiple of 8 ≥ 8/3 × 512 = 1365.33) | `gate`, `up`, `down`         |

SwiGLU uses two parallel input projections: `down(silu(gate(x)) * up(x))`.

## `Block`

```python
class Block(nn.Module):
    def __init__(self, config: dict) -> None: ...
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
```

Pre-norm transformer block. Layout: `LayerNorm → Attention → residual, LayerNorm → MLP → residual`. Uses `ln_1` and `ln_2` (standard `nn.LayerNorm`).

## `GPT`

```python
class GPT(nn.Module):
    def __init__(self, config: dict) -> None: ...
    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]: ...

    @classmethod
    def from_config(cls, run_name: str) -> _EvalWrapper: ...
```

Full GPT language model. Config keys required: `n_layer`, `n_embd`, `n_head`, `n_kv_head`, `mlp_type`, `pos_emb_type`, `use_qk_norm`, `seq_len`, `vocab_size`, `padded_vocab_size`, `dropout`. Optional: `gradient_checkpointing` (default `False`), `tie_embeddings` (default `False`).

- `wpe` (positional embedding) is only registered when `pos_emb_type == "learned"`.
- `forward()` always returns `(logits, None)` where logits has shape `(B, T, 50304)`. The `None` is a placeholder — train.py computes cross-entropy externally.
- `forward()` supports **gradient checkpointing**: when `config["gradient_checkpointing"]` is `True` and the model is in training mode, each `Block` call is wrapped with `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`. Activations are recomputed during backward, cutting peak VRAM ~50% at ~1.33× FLOPs cost. Only enabled for stage1_gqa (n_layer=16 exhausts 6 GB VRAM otherwise).
- `from_config(run_name)` searches `EXPLORATION_RUNS` then `ABLATION_RUNS`, instantiates a GPT in eval mode, and wraps it in `_EvalWrapper` (logits sliced to 50257, tuple return).

## Weight Tying (`tie_embeddings`)

When `config["tie_embeddings"] == True`, `lm_head.weight` is set equal to `transformer.wte.weight` after model construction — they share the same parameter tensor. The `lm_head` bias remains independent (none by default).

**Effect on parameter count**: tying removes the separate `lm_head` weight matrix (`padded_vocab_size × n_embd` = 50304 × 512 ≈ 25.8 M parameters), reducing the model from ~135 M to ~96 M parameters at the default config.

**Constraints**:
- Must be applied after `__init__` completes, before any optimizer group is formed — the tied weight must appear in exactly one optimizer group.
- Muon eligibility check (`param.ndim == 2`) still holds; the shared weight is counted once.
- `load_model()` re-applies the tie after loading `model_state_dict` so contest evaluation is correct.

## Weight Initialisation

`GPT.__init__` calls `self.apply(self._init_weights)` as its final step to initialise all submodule weights deterministically.

### `_init_weights(module)`

| Module type        | Weight init                    | Bias init       |
|--------------------|-------------------------------|-----------------|
| `nn.Linear`        | `normal_(mean=0, std=0.02)`   | `zeros_` if present |
| `nn.Embedding`     | `normal_(mean=0, std=0.02)`   | —               |

**Residual projection scaling**: Layers that feed directly into a residual stream addition are marked with `._is_residual_proj = True` and have their std scaled down by `1 / sqrt(2 * n_layer)` (GPT-2 paper convention). This prevents residual-stream variance from growing linearly with depth.

The three residual projections marked are:

| Class                  | Attribute         | Role                                    |
|------------------------|-------------------|-----------------------------------------|
| `CausalSelfAttention`  | `c_proj`          | Attention output → residual             |
| `MLP` (gelu / relu2)   | `c_proj_mlp`      | MLP output → residual                   |
| `MLP` (swiglu)         | `down`            | SwiGLU down-projection → residual       |

### Effect on initial perplexity

Without `_init_weights`, `nn.Embedding` uses PyTorch's default `std=1.0`. With `tie_embeddings=True` (lm_head shares wte), logit std ≈ √768 ≈ 27.7 at `n_embd=512`, producing initial CE ≈ 10.8 + 384 ≈ 395–500 nats/token (val_ppl ≈ 10¹⁷).

After the fix: wte std ≈ 0.020, logit std ≈ 1.0, initial CE ≈ ln(50257) ≈ 10.8 nats/token.

**Weight tying is preserved**: `self.apply()` modifies weights in-place; since `lm_head.weight` and `transformer.wte.weight` are the same tensor object, the alias holds after `_init_weights` runs.

## New Architecture Flags (production_v2)

Four new config flags extend `GPT`, `Block`, and `CausalSelfAttention` with optional architecture features. All default to their "off" values so existing runs are unaffected.

### `bias` (default `True`)

When `False`, all `nn.Linear` layers in `CausalSelfAttention` and `MLP` are constructed with `bias=False`:

| Class                  | Affected layers                             |
|------------------------|---------------------------------------------|
| `CausalSelfAttention`  | `c_attn`, `c_proj`                          |
| `MLP` (`gelu`/`relu2`) | `c_fc`, `c_proj_mlp`                        |
| `MLP` (`swiglu`)       | `gate`, `up`, `down`                        |

`lm_head` is always bias-free regardless of this flag. `nn.LayerNorm` bias is also unaffected.

### `logit_softcap` (default `0.0`)

When `> 0.0`, applies a `tanh`-based soft-cap to logits in `GPT.forward` before returning:

```python
logits = torch.tanh(logits / logit_softcap) * logit_softcap
```

Bounds logit magnitudes and prevents extreme logit values. Typical value: `15.0`.

### `use_value_residual` (default `False`)

Implements a value-residual connection from block 0 to every subsequent block, inspired by Value Residual Learning.

**Mechanism**: Block 0 exports its post-projection V tensor. Each block `k > 0` blends its own V with block 0's V:

```
v = λ1 * v0 + λ2 * v_block
```

where `λ1 = nn.Parameter(zeros(1))` and `λ2 = nn.Parameter(ones(1))` are per-block learnable scalars. Zero-init of `λ1` ensures training starts equivalent to no residual.

**Signature changes**:

```python
class CausalSelfAttention(nn.Module):
    def __init__(self, config: dict, block_idx: int = 0) -> None: ...
    # lambdas only created when block_idx > 0
    def forward(
        self, x: torch.Tensor, v0_residual: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]: ...
    # when feature enabled: returns (output, v_to_export); v_to_export is non-None only for block 0

class Block(nn.Module):
    def __init__(self, config: dict, block_idx: int = 0) -> None: ...
    # block_idx passed through to CausalSelfAttention
    def forward(
        self, x: torch.Tensor, v0_residual: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]: ...
```

`GPT.forward` manages the `v0` tensor across blocks internally when this feature is active.

### `use_unet_skip` (default `False`)

Adds U-Net-style skip connections between symmetric encoder/decoder block pairs.

**Layout** (for `n_layer=N`):
- Blocks `0 .. N//2 - 1`: encoder blocks — output pushed onto a skip stack after each block (uses `floor(N/2)` encoder blocks)
- Blocks `N//2 .. N - 1`: decoder blocks — pop one skip from the stack, inject into input (uses `ceil(N/2)` decoder blocks)

For **even** `n_layer`, encoder and decoder counts are equal (`N//2` each). No middle block.

For **odd** `n_layer`, block `N//2` (the middle block) is a standalone block with no skip partner — it runs as a plain `Block` with no skip injection. Encoder pushes `floor(N/2)` values; decoder pops `floor(N/2)` values (one per decoder block excluding the middle).

**Implementation detail — ceiling-division fix**: In `Block.__init__`, the `is_decoder` flag is set when `block_idx >= (n_layer + 1) // 2` (ceiling division). In `GPT.forward`, the pop condition also uses `(n_layer + 1) // 2` as the threshold. This ensures the middle block for odd `n_layer` is treated as a standalone (not a decoder), preventing a stack underflow. Using `n_layer // 2` (floor) would incorrectly classify the middle block as a decoder and attempt a pop from an empty stack.

**Odd n_layer fix (2026-05-20):** The pop condition uses `(n_layer + 1) // 2` (ceiling division), not `n_layer // 2` (floor). For odd n_layer, this makes the middle block (index `n_layer // 2`) a standalone block with no skip partner — balancing 11 pushes and 11 pops for n_layer=23. Even n_layer is unaffected since ceil equals floor for even numbers.

**Skip injection** (before the decoder block's LayerNorm/attention):

```python
x_in = x + block.skip_alpha * skip
```

`skip_alpha = nn.Parameter(zeros(1))` is added to each decoder `Block`. Zero-init means training starts equivalent to no skip connection.

## `_EvalWrapper`

```python
class _EvalWrapper(nn.Module):
    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, None]: ...
```

Returned by `GPT.from_config()`. Delegates `parameters()` and `named_parameters()` to the underlying GPT. `forward()` returns `(logits[:, :, :50257], None)`.

## `_ContestWrapper`

```python
class _ContestWrapper(nn.Module):
    def forward(self, idx: torch.Tensor) -> torch.Tensor: ...
```

Returned by `load_model()`. `forward()` returns `logits[:, :, :50257]` as a plain tensor (no tuple) — matches the interface expected by contest `evaluate.py`.

## `load_model()`

```python
def load_model(checkpoint_path: str, device: str) -> nn.Module:
```

Contest entry point. Loads `checkpoint.pt`, reconstructs a `GPT` from the embedded config, loads the `model_state_dict`, places the model on `device` in eval mode, and returns a `_ContestWrapper`.

Checkpoint format:

```python
{
    "model_state_dict": ...,
    "config": <RunConfig dict>,
    "step": int,
    "tokens_seen": int,
    "val_ppl": float,
    "optimizer_state": ...,
}
```

## Usage

```python
# Training
model = GPT(config).to(torch.bfloat16).to(device)
logits, _ = model(x)   # (B, T, 50304) — slice to 50257 for CE loss

# Internal evaluation
wrapper = GPT.from_config("stage1_baseline")
logits, _ = wrapper(idx)   # (B, T, 50257)

# Contest evaluation
model = load_model("runs/stage1_baseline/checkpoint.pt", "cuda")
logits = model(input_ids)  # (B, T, 50257) — plain tensor
```
