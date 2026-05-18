"""configs/production_2b.py — Chinchilla-optimal 2B-token production run.

Vanilla nanoGPT (~96M params, weight-tied) trained with Muon + AdamW on FineWeb-Edu.
Same architecture as local_test; scaled budget for the full training run.
Terminates via token_budget (2B tokens) with a 40-hour wall-clock safety cap.
"""

PRODUCTION_2B_CONFIG: dict = {
    "run_name": "production_2b",
    "run_type": "production",
    # Architecture (same as local_test)
    "n_layer": 8,
    "n_head": 12,
    "n_kv_head": 12,
    "n_embd": 768,
    "seq_len": 1024,
    "vocab_size": 50257,
    "padded_vocab_size": 50304,
    "pos_emb_type": "learned",
    "mlp_type": "gelu",
    "use_qk_norm": False,
    "tie_embeddings": True,
    "dropout": 0.0,
    "gradient_checkpointing": False,
    # Optimizer
    "optimizer": "muon",
    "muon_lr": 0.02,
    "muon_momentum": 0.95,
    "adamw_lr": 3e-4,
    "weight_decay": 0.1,
    "adamw_betas": (0.9, 0.95),
    "grad_clip": 1.0,
    # LR schedule — token_budget drives total_steps, cosine spans the full run
    "warmup_iters": 300,  # ~1% of 30 517 total steps
    "min_lr_ratio": 0.1,
    # Batching — 65 536 tokens/step (4 * 16 * 1024)
    "batch_size": 4,
    "grad_accum": 16,
    # Termination — token_budget is primary; max_minutes is a 40-hour safety cap
    "token_budget": 2_000_000_000,
    "max_minutes": 2400,
    # Evaluation
    "eval_interval": 500,
    "throughput_threshold": 15000,
    # Hardware
    "dtype": "bfloat16",
    "compile": True,
}

EXPLORATION_RUNS = [PRODUCTION_2B_CONFIG]
