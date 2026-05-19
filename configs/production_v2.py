"""
Production V2 configuration — modded-nanogpt-style ~96M parameter run.

Combines all winning ablation features (RoPE, SwiGLU, QK-Norm, Muon) with
new architectural additions: value residual blending, U-Net skip connections,
tanh logit soft-capping, bias-free Linear layers, and WSD LR schedule.

Target: Chinchilla-optimal 5B-token run on a single RTX 4050 (6 GB VRAM).
Estimated wall-clock: ~60–80 hours at ~17,000+ tokens/sec.

Architecture summary (n_embd=768, n_layer=8, n_head=12, MHA):
  - SwiGLU hidden_dim = 2048  (8/3 × 768 = 2048.0 → multiple of 8)
  - head_dim = 64  (768 / 12)
  - padded_vocab_size = 50304  (GPU-friendly, logits sliced to 50257 at eval)
  - Verified param count: ~95.3M  (within 100M cap)
"""

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PRODUCTION_V2_CONFIG: dict = {
    # ── Identity ──────────────────────────────────────────────────────────
    "run_name": "production_v2",
    "run_type": "final",           # activates plateau detection

    # ── Architecture ──────────────────────────────────────────────────────
    "n_layer": 8,
    "n_head": 12,                  # head_dim = 768 / 12 = 64
    "n_kv_head": 12,               # MHA: n_kv_head == n_head (no GQA)
    "n_embd": 768,
    "seq_len": 1024,
    "vocab_size": 50257,
    "padded_vocab_size": 50304,

    # ── Positional / attention style ──────────────────────────────────────
    "pos_emb_type": "rope",        # RoPE; no wpe embedding table created
    "mlp_type": "swiglu",          # SwiGLU; hidden_dim = 2048 for n_embd=768
    "use_qk_norm": True,           # RMSNorm on Q and K before attention scores
    "tie_embeddings": True,        # lm_head.weight = wte.weight (saves ~38.6M params from lm_head count)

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

EXPLORATION_RUNS: list[dict] = [PRODUCTION_V2_CONFIG]
