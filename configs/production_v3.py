"""
Production V3 configuration — modded-nanoGPT style 98M architecture.

23 layers at n_embd=512 (deeper, narrower than v2's 8×768).
SwiGLU hidden=1368, head_dim=64.

Combines all winning ablation features (RoPE, SwiGLU, QK-Norm, Muon) with
value residual blending, U-Net skip connections, tanh logit soft-capping,
bias-free Linear layers, and WSD LR schedule.

Target: Chinchilla-optimal 5B-token run on a single RTX 4050 (6 GB VRAM).

Architecture summary (n_embd=512, n_layer=23, n_head=8, MHA):
  - SwiGLU hidden_dim = 1368  (nearest multiple of 8 above 8/3 × 512)
  - head_dim = 64  (512 / 8)
  - padded_vocab_size = 50304  (GPU-friendly, logits sliced to 50257 at eval)
  - U-Net: encoder blocks 0-10 (11 pushes), middle block 11, decoder blocks 12-22 (11 pops)
"""

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PRODUCTION_V3_CONFIG: dict = {
    # ── Identity ──────────────────────────────────────────────────────────
    "run_name": "production_v3",
    "run_type": "final",           # activates plateau detection

    # ── Architecture ──────────────────────────────────────────────────────
    "n_layer": 23,
    "n_head": 8,                   # head_dim = 512 / 8 = 64
    "n_kv_head": 8,                # MHA: n_kv_head == n_head (no GQA)
    "n_embd": 512,
    "seq_len": 1024,
    "vocab_size": 50257,
    "padded_vocab_size": 50304,

    # ── Positional / attention style ──────────────────────────────────────
    "pos_emb_type": "rope",        # RoPE; no wpe embedding table created
    "mlp_type": "swiglu",          # SwiGLU; hidden_dim = 1368 for n_embd=512
    "use_qk_norm": True,           # RMSNorm on Q and K before attention scores
    "tie_embeddings": True,        # lm_head.weight = wte.weight (saves ~25.8M params from lm_head count)

    # ── New architectural features ─────────────────────────────────────────
    "bias": False,                 # all Linear layers are bias-free
    "use_value_residual": True,    # value residual blending across blocks
    "use_unet_skip": True,         # U-Net skip connections (encoder → decoder halves)
    "logit_softcap": 15.0,         # tanh(logits/15)*15 — Gemma-style logit capping

    # ── Regularisation ────────────────────────────────────────────────────
    "dropout": 0.0,

    # ── Memory ────────────────────────────────────────────────────────────
    "gradient_checkpointing": True,  # required: value-residual adds activation memory

    # ── Optimizer ─────────────────────────────────────────────────────────
    "optimizer": "muon",
    "muon_lr": 0.04,
    "muon_momentum": 0.95,
    "adamw_lr": 6e-4,
    "weight_decay": 0.1,
    "adamw_betas": (0.9, 0.95),
    "grad_clip": 1.0,

    # ── LR schedule ───────────────────────────────────────────────────────
    "lr_schedule": "wsd",          # Warmup–Stable–Decay
    "warmup_iters": 500,
    "wsd_decay_frac": 0.2,         # last 20% of budget is cosine decay
    "min_lr_ratio": 0.0,           # WSD ends at 0 (full decay to zero)

    # ── Batch / throughput ────────────────────────────────────────────────
    "batch_size": 4,
    "grad_accum": 16,              # effective 65,536 tokens/step (4×1024×16)

    # ── Budget / termination ──────────────────────────────────────────────
    "token_budget": 5_000_000_000,   # 5B token hard cap
    "max_minutes": 6000,             # 100-hour safety cap
    "plateau_patience": 1500,        # steps without >0.01 val_ppl improvement

    # ── Evaluation ────────────────────────────────────────────────────────
    "eval_interval": 500,
    "throughput_threshold": 12000,   # lowered from 15000 for added compute

    # ── Precision / compilation ───────────────────────────────────────────
    "dtype": "bfloat16",
    "compile": True,
}

# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

EXPLORATION_RUNS: list[dict] = [PRODUCTION_V3_CONFIG]
