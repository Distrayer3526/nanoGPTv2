# SPEC.md — nanoGPTv2 Ablation Harness

---

## Overview

A fully autonomous training and experimentation harness that runs a sequence of nanoGPT ablation experiments end-to-end on a single RTX 4050 laptop GPU (6 GB VRAM). Two pipelines:

**System 1 — Exploration:** Runs 7 orthogonal Stage 1 identification runs at 75 M tokens each, auto-selects the top 3 improvements over baseline by final val PPL, runs 3 progressive combination validation runs at 150 M tokens, then exits cleanly writing `EXPLORATION_RESULTS.md` for human review.

**System 2 — Ablations:** Runs 4 sequential ablation runs (baseline → +modern arch → +Muon → full) at 150 M / 150 M / 150 M / 500 M tokens respectively, producing val PPL curves, loss curves, a PPL comparison line chart, and a HuggingFace-ready submission checkpoint.

Once either pipeline is started it requires no human input until completion. It handles periodic checkpointing, crash recovery, plateau-based early stopping, throughput monitoring, and Windows desktop notifications for unexpected failures. All model parameters and hyperparameters live in config files only — never hardcoded.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.14.4 |
| ML Framework | PyTorch 2.11.0+cu130 |
| GPU | RTX 4050, 6 GB VRAM (Ada Lovelace, compute capability 8.9) |
| Precision | bfloat16 (verified supported) |
| Attention | PyTorch SDPA default; optional FA2 fallback |
| Tokenizer | GPT-2 BPE via tiktoken; vocab_size=50257, padded to 50304 internally |
| Logging | CSV + matplotlib |
| Evaluation | Subprocess call to contest `evaluate.py` once per completed run |
| Hosting | HuggingFace model repo for submission |
| Package Manager | Existing `cse251b` conda environment |
| Reference Directory | `../nanoGPT` — read-only; check for `evaluate.py`, `val.bin`, data shards; never copy implementation |
| Storage | CSV logs, JSON state files, `.pt` checkpoints |

---

## Data Model

### RunConfig
```
run_name:          str
run_type:          str           # "shakespeare" | "stage1" | "stage2" | "ablation" | "final"
token_budget:      int
n_layer:           int
n_embd:            int
n_head:            int
n_kv_head:         int           # equals n_head unless GQA is active
mlp_type:          str           # "gelu" | "relu2" | "swiglu"
pos_emb_type:      str           # "learned" | "rope"
use_qk_norm:       bool
optimizer:         str           # "adamw" | "muon"
tied_embeddings:   bool          # always False
batch_size:        int           # default 32, OOM fallback 16
grad_accum:        int           # default 4, OOM fallback 8
max_lr:            float         # 6e-4 for AdamW, 0.02 for Muon
min_lr:            float         # 6e-5 for AdamW, 0.002 for Muon
warmup_iters:      int           # 10% of total steps, minimum 50
weight_decay:      float         # 0.3
dropout:           float         # 0.1
grad_clip:         float         # 1.0
seq_len:           int           # always 1024
vocab_size:        int           # always 50257
padded_vocab_size: int           # always 50304
teacher_model:     str | None    # None unless --teacher flag set
```

### RunState
```
run_name:        str
status:          str             # "pending" | "running" | "completed" | "early_stopped" | "failed"
current_step:    int
tokens_seen:     int
last_checkpoint: str
best_val_ppl:    float
plateau_counter: int
started_at:      str
completed_at:    str | None
```

### Checkpoint (fields saved inside `.pt` file)
```
model_state_dict: dict           # uses padded_vocab_size=50304 internally
optimizer_state:  dict
config:           dict           # RunConfig as plain dict
step:             int
tokens_seen:      int
val_ppl:          float
```
Note: `load_model()` slices logits to `[:, :, :50257]` before returning.

### TrainingLog (CSV — one row per val check)
```
step, tokens_seen, train_loss, val_loss, val_ppl, tokens_per_sec, timestamp
```
Constraint: `val_ppl == exp(val_loss)` to 4 decimal places.

---

## Routes

| Command | Description |
|---|---|
| `python run_exploration.py` | Full System 1 pipeline; exits after `EXPLORATION_RESULTS.md` |
| `python run_exploration.py --model <name>` | Run one specific exploration config |
| `python run_exploration.py --help` | Lists all valid model names |
| `python run_ablations.py` | Full System 2 pipeline |
| `python run_ablations.py --model <name>` | Run one specific ablation config |
| `python run_ablations.py --teacher SmolLM2-1.7B` | Enables distillation for the final run |
| `python run_ablations.py --help` | Lists all valid model names |
| `python train.py --config <path> --model <name>` | Single training run; resumes if checkpoint exists |
| `python evaluate.py --model_dir <path>` | Contest eval script (subprocess only — not called directly by user) |
| `python plot.py --runs <names>` | Generates loss curves and PPL comparison chart |
| `python prepare_submission.py --run <name>` | Formats checkpoint for HuggingFace |

---

## Features (v1 scope — IN)

### Shakespeare debug run
verify: 20 steps complete without error, loss decreases from step 1 to step 20, param count matches config assertion, forward pass `(1, 1024)` produces output `(1, 1024, 50257)`.

### Stage 1 — Seven identification runs
Runs: baseline, +Muon, +RoPE, +QK-Norm, +ReLU², +SwiGLU, +GQA — each at 75 M tokens.
verify: All 7 runs complete sequentially without intervention; each produces a `completed` `run_state.json` and `train_log.csv` with `val_ppl` column populated.

### Stage 1 — Auto-ranking and top-3 selection
verify: After 7 runs, orchestrator prints ranked table by final val PPL, writes selection to `EXPLORATION_RESULTS.md`, exits cleanly with code 0.

### Stage 2 — Three progressive combination runs (150 M tokens each)
verify: Stage 2 RunConfigs auto-generated and appended to `configs/exploration_runs.py` before training starts; each run adds exactly one more modification cumulatively; `EXPLORATION_RESULTS.md` contains Stage 2 results and comparison to 49.47 PPL baseline.

### Ablation sequential queue (4 runs: 150 M / 150 M / 150 M / 500 M tokens)
verify: All 4 runs complete sequentially; each `run_state.json` shows `status: completed`; next run starts automatically without intervention.

### Periodic checkpointing (every 500 steps)
verify: Kill run at step 50, restart with same config, training resumes from step 50 not step 0; `tokens_seen` in log picks up from checkpoint.

### Plateau early stopping (Stage 2 and ablation runs only)
Threshold: val_ppl must improve by > 0.01 vs best seen, evaluated every 250 steps; triggers after 700 consecutive non-improving steps.
verify: Inject frozen val_ppl for 700 consecutive steps; harness stops training, writes `status: early_stopped` to `run_state.json`, moves to next queued run.

### Throughput monitoring
verify: Simulate `tokens_per_sec=0` for two consecutive measurements; Windows desktop notification fires; training does not continue silently.

### Unexpected error handling
verify: Raise deliberate unhandled exception inside `train.py`; harness catches it, fires Windows desktop notification, writes exception and recovery options to `runs/<name>/NEEDS_ATTENTION.txt`; does not proceed to next run.

### Parameter count assertion
Expected counts:
- baseline: 96,169,984
- modern arch (RoPE+untied): 95,645,696
- GQA config: 97,748,968

Hard limit: 100 M parameters. **This limit cannot be modified without explicit notice to the user.**
verify: Run aborts before GPU use if any assertion fails.

### Val PPL logging (every 250 steps over 524,288 tokens)
verify: `train_log.csv` contains all 7 columns; `val_ppl == exp(val_loss)` to 4 decimal places.

### Loss curve and PPL line chart per run
verify: `outputs/<run_name>_loss_curve.png` and `outputs/<run_name>_ppl_curve.png` exist after each run; x-axis is `tokens_seen`, not steps.

### PPL comparison chart across all ablation runs
verify: `outputs/comparison_ppl.png` exists after all ablation runs; shows one line per run on same axes with legend matching run names.

### Logit slicing
verify: `load_model()` returns logits of shape `(batch, seq, 50257)` for any input of shape `(batch, 1024)`; asserted in unit test with dummy input `(1, 1024)`.

### HuggingFace submission prep
verify: `prepare_submission.py` copies best `checkpoint.pt`, `model.py`, `config.json` to `submission/`; running `evaluate.py --model_dir submission/` against `val.bin` completes without error and prints a PPL number.

### LaTeX report
verify: `submission/milestone_report.tex` contains no unfilled placeholders after ablation runs complete.

### OOM fallback
Fallback: `batch_size=32 → 16`, `grad_accum=4 → 8`; logged to run state.
verify: If `batch_size=32` raises CUDA OOM, harness automatically retries with `batch_size=16 grad_accum=8`.

### Knowledge distillation via `--teacher` flag
Combined loss: `cross_entropy + 0.5 × KL_divergence(student_logits, teacher_logits)`.
verify: When `--teacher SmolLM2-1.7B` is passed, teacher loaded in no-grad mode; combined loss formula applied; teacher forward pass does not accumulate gradients.

---

## Out of Scope (Deferred)

- Multi-GPU / DDP support
- Email notifications
- Automatic architecture selection bypassing human decision point
- FP8 training
- Sliding window attention
- Value embeddings
- Per-layer residual scalars
- Model ensembling
- Any Stage 1 modifications beyond the 7-run list

---

## File Structure

```
nanoGPTv2/
├── configs/
│   ├── base_config.py           # shared defaults
│   ├── exploration_runs.py      # Stage 1 + Stage 2 RunConfigs (Stage 2 appended at runtime)
│   └── ablation_runs.py         # 4 ablation RunConfigs
├── runs/
│   └── <descriptive_run_name>/
│       ├── config.json
│       ├── checkpoint.pt        # latest mid-run + final only
│       ├── train_log.csv
│       ├── run_state.json
│       ├── compile_error.log    # if torch.compile fails
│       └── NEEDS_ATTENTION.txt  # if unexpected error occurs
├── outputs/
│   ├── <run_name>_loss_curve.png
│   ├── <run_name>_ppl_curve.png
│   └── comparison_ppl.png
├── submission/
│   ├── checkpoint.pt
│   ├── model.py
│   ├── config.json
│   ├── milestone_report.tex
│   └── figures/
├── wiki/
│   ├── _index.md
│   ├── _architecture.md
│   ├── _patterns.md
│   ├── modules/
│   ├── concepts/
│   ├── decisions/
│   └── learnings/
├── EXPLORATION_RESULTS.md       # written by run_exploration.py before exit
├── SPEC.md
├── CLAUDE.md
├── PLAN.md
├── README.md
├── run_exploration.py
├── run_ablations.py
├── train.py
├── model.py
├── plot.py
└── prepare_submission.py
```
