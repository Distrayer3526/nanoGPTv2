# SPEC.md — nanoGPTv2

## Overview

Train a nanoGPT (~96M param, weight-tied) on FineWeb-Edu for CSE 251B. The model uses
Muon + AdamW optimizers, GELU MLP, learned positional embeddings, and standard MHA.
Current goal: local validation on an RTX 4050 before the DSMLP A30 run.

Prior stage1/stage2 ablation runs are archived in `runs/_archive/`.

---

## Tech Stack

- Python 3.14.4
- PyTorch 2.11.0+cu130
- Single GPU: RTX 4050, 6 GB VRAM (Ada Lovelace, compute capability 8.9)
- Precision: bfloat16
- Tokenizer: GPT-2 BPE via tiktoken; vocab_size=50257, padded to 50304 internally
- matplotlib (plotting)
- ruff (linting, configured in pyproject.toml)
- conda env: cse251b
- Reference directory: `../nanoGPT` (read-only)

---

## Data Model

### ModelConfig (dict keys)

| Key | Type | Description |
|---|---|---|
| `run_name` | `str` | Unique run identifier |
| `run_type` | `str` | `"shakespeare"` \| `"stage1"` \| `"stage2"` \| `"ablation"` \| `"final"` \| `"local_test"` |
| `n_layer` | `int` | Number of transformer blocks |
| `n_embd` | `int` | Embedding dimension |
| `n_head` | `int` | Number of attention heads |
| `n_kv_head` | `int` | Number of KV heads (equals `n_head` unless GQA) |
| `seq_len` | `int` | Sequence length (always 1024 for production) |
| `vocab_size` | `int` | True vocabulary size (always 50257) |
| `padded_vocab_size` | `int` | GPU-aligned vocab size (always 50304) |
| `pos_emb_type` | `str` | `"learned"` \| `"rope"` |
| `mlp_type` | `str` | `"gelu"` \| `"relu2"` \| `"swiglu"` |
| `use_qk_norm` | `bool` | RMSNorm on Q and K before attention scores |
| `tie_embeddings` | `bool` | Share weights between wte and lm_head |
| `dropout` | `float` | Dropout probability (0.0 for production) |
| `gradient_checkpointing` | `bool` | Recompute activations during backward (GQA runs) |
| `optimizer` | `str` | `"adamw"` \| `"muon"` |
| `muon_lr` | `float` | Muon learning rate (default 0.02) |
| `muon_momentum` | `float` | Muon momentum coefficient (default 0.95) |
| `adamw_lr` | `float` | AdamW learning rate (default 3e-4) |
| `adamw_betas` | `tuple` | AdamW beta coefficients (default (0.9, 0.95)) |
| `weight_decay` | `float` | AdamW weight decay (default 0.1) |
| `grad_clip` | `float` | Gradient clipping norm (default 1.0) |
| `warmup_iters` | `int` | LR warmup steps |
| `min_lr_ratio` | `float` | min_lr = max_lr * min_lr_ratio (default 0.1) |
| `batch_size` | `int` | Micro-batch size |
| `grad_accum` | `int` | Gradient accumulation steps |
| `token_budget` | `int` | (optional) Total tokens to train on; omit for wall-clock termination |
| `max_minutes` | `float` | (optional) Wall-clock termination limit in minutes |
| `eval_interval` | `int` | Steps between val evaluations (default 250; local_test uses 150) |
| `throughput_threshold` | `int` | Min tokens/s before stall alert (0 = disabled) |
| `dtype` | `str` | `"bfloat16"` |
| `compile` | `bool` | Attempt `torch.compile` (graceful fallback on failure) |

### TrainingLog (CSV columns)

```
step, tokens_seen, train_loss, step_time_ms, val_loss, val_ppl, tokens_per_sec, timestamp
```

- Logged every training step; `val_loss` and `val_ppl` are empty on non-validation steps.
- `val_ppl == exp(val_loss)` is enforced by CsvLogger (recomputed, not passed through).
- `step_time_ms` is wall-clock time for the training step only (excludes val eval time).

### Checkpoint (torch .pt format)

```
model_state_dict:  dict    # uses padded_vocab_size=50304 internally
optimizer_state:   dict | list[dict]   # list of two dicts when using Muon
config:            dict    # RunConfig as plain dict
step:              int
tokens_seen:       int
val_ppl:           float
```

Note: `load_model()` wraps the GPT in `_ContestWrapper` which slices logits to `[:, :, :50257]`.

---

## Features

### model.py

- `GPT`: weight tying (`tie_embeddings`), MHA/GQA attention, GELU/ReLU2/SwiGLU MLPs,
  learned/RoPE positional embeddings, optional QK-Norm
- `padded_vocab_size=50304` used internally; logits sliced to 50257 only at eval boundary
  (`_EvalWrapper` for training eval, `_ContestWrapper` for contest `evaluate.py`)
- `RMSNorm`: no learnable scale; used for QK-Norm only
- `RotaryEmbedding`: precomputed cos/sin tables, base=10,000
- `CausalSelfAttention`: GQA via expand+reshape (not repeat_interleave; avoids CUDA kernel bug on RTX 4050)
- `MLP`: GELU/ReLU2 use hidden_dim=4×n_embd; SwiGLU uses hidden_dim=1,368
- Gradient checkpointing (`gradient_checkpointing=True`) for GQA runs (n_layer=16)
- `GPT.from_config(run_name)`: returns `_EvalWrapper` (forward returns tuple)
- `load_model(checkpoint_path, device)`: returns `_ContestWrapper` (forward returns tensor only)

### train.py

- Wall-clock termination (`max_minutes` config key); `token_budget` not used in local_test
- Per-step CSV logging via `CsvLogger` (every step, not just val steps)
- Per-optimizer LR scheduling: `muon_lr` and `adamw_lr` each scaled independently via
  cosine decay from their respective initial values using a shared `lr_ratio` signal
- Two-sided parameter count assertion for `local_test` run type: 90M–100M
- Step-10 assertions: bfloat16 dtype, compile status warning, throughput threshold check
- Plateau detection (stage2/ablation/final only): val_ppl must improve > 0.01 vs best;
  700 consecutive non-improving steps triggers early stop
- OOM fallback: VRAM pre-flight heuristic reduces batch_size before training starts;
  in-loop fallback tiers: 32→16→8→4 (batch_size), 4→8→16→32 (grad_accum)
- `torch.compile`: eager pre-flight probe on tiny input; falls back to raw model on failure;
  error logged to `runs/<name>/compile_error.log`
- Checkpoint retention: latest mid-run (`checkpoint_step{N}.pt`) + final only
- Knowledge distillation: CE + 0.5 × KL (requires VRAM guard; A30/5090 only)
- Contest `evaluate.py` subprocess called after completed non-shakespeare runs

### logger.py

- `CsvLogger`: 8-column append-mode CSV (step, tokens_seen, train_loss, step_time_ms,
  val_loss, val_ppl, tokens_per_sec, timestamp); writes every training step
- `RunState`: manages `run_state.json` with status, current_step, tokens_seen,
  best_val_ppl, plateau_counter, started_at, completed_at

### muon.py

- `Muon` optimizer: Newton-Schulz orthogonalization (quintic, 6 iterations),
  Nesterov momentum, RMS=1 scaling by aspect ratio
- `make_optimizer_groups`: splits params into Muon (2D matrices passing `_is_muon_eligible`)
  and AdamW (embeddings/norms/biases/lm_head); asserts no overlap
- `_is_muon_eligible`: param.ndim==2 AND name does not contain wte/wpe/lm_head/ln_/norm/rmsnorm
  AND name does not end with .bias

### smoke_test.py

- 20-step loss check on CPU or GPU
- Uses tiny config (n_layer=2, n_embd=128) with Muon + AdamW
- Asserts `final_loss < initial_loss`

---

## Conventions and Rules

- `padded_vocab_size = 50304` internally; slice to 50257 only at eval wrapper boundary
- `snake_case` for functions/variables; `PascalCase` for classes
- Type hints and docstrings required on all function signatures
- `pathlib.Path` everywhere; no hardcoded absolute paths
- CSV logger for training progress; bare `print()` for startup/notifications only
- Never exceed 100M params; `local_test` run type must be 90M–100M (two-sided assertion)
- Never apply Muon to params where `ndim != 2` or name matches wte/wpe/lm_head/bias/ln_/norm
- Checkpoint retention: latest mid-run + final only; earlier mid-run checkpoints deleted on save
- OOM fallback tiers: batch_size 32→16→8→4; grad_accum 4→8→16→32
- Plateau detection: val_ppl must improve > 0.01 vs best; 700 consecutive non-improving steps
  triggers early stop; stage2/ablation/final run types only
- `eval_interval` from config (default 250); local_test uses 150
- `muon_lr` and `adamw_lr` independently scheduled via cosine from their respective initial values
- `max_minutes` triggers wall-clock termination; `token_budget` not used in local_test
- RoPE base frequency = 10,000
- QK-Norm = RMSNorm on Q and K before attention scores; no learnable scale
- SwiGLU hidden dim = 1,368 (nearest multiple of 8 above 8/3 × 512)
- GQA run: `n_layer=16`, `n_kv_head=4`
- `torch.compile`: attempt with eager pre-flight probe; graceful fallback; log exception to
  `runs/<name>/compile_error.log`; single warning line

---

## File Structure

```
nanoGPTv2/
├── configs/
│   ├── local_test.py            # 30-min local validation run config
│   ├── exploration_runs.py      # Stage 1 + Stage 2 RunConfigs
│   └── ablation_runs.py         # 4 ablation RunConfigs
├── runs/
│   ├── <run_name>/
│   │   ├── config.json
│   │   ├── checkpoint.pt        # copy of most recent checkpoint
│   │   ├── checkpoint_step{N}.pt  # latest mid-run (only one kept at a time)
│   │   ├── checkpoint_final.pt
│   │   ├── model.py             # copy of model.py at training time
│   │   ├── train_log.csv
│   │   ├── run_state.json
│   │   ├── compile_error.log    # if torch.compile fails
│   │   └── NEEDS_ATTENTION.txt  # if unexpected error occurs
│   └── _archive/               # prior stage1/stage2 ablation runs
├── submission/
│   ├── checkpoint.pt
│   ├── model.py
│   ├── config.json
│   ├── milestone_report.tex
│   └── figures/
├── wiki/
│   ├── _index.md
│   ├── modules/
│   ├── decisions/
│   └── learnings/
├── SPEC.md
├── CLAUDE.md
├── PLAN.md
├── model.py
├── train.py
├── logger.py
├── muon.py
├── data_loader.py
├── smoke_test.py
├── plot.py
├── prepare_submission.py
├── run_exploration.py
├── run_ablations.py
└── pyproject.toml               # ruff lint config
```
