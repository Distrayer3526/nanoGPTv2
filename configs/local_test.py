"""configs/local_test.py — 30-minute local validation run config.

Vanilla nanoGPT (~96M params, weight-tied) trained with Muon + AdamW on FineWeb-Edu data.
Terminates via wall-clock (max_minutes=30) rather than token budget.
"""

LOCAL_TEST_CONFIG = {
    "run_name": "local_test",
    "run_type": "local_test",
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
    # LR schedule
    "warmup_iters": 100,
    "min_lr_ratio": 0.1,
    # Batching
    "batch_size": 4,
    "grad_accum": 16,
    # Termination
    "max_minutes": 30,
    # Evaluation
    "eval_interval": 150,
    "throughput_threshold": 15000,
    # Hardware
    "dtype": "bfloat16",
    "compile": True,
}

EXPLORATION_RUNS = [LOCAL_TEST_CONFIG]
