---
title: train
type: module
source_files: train.py
last_updated: 2026-05-19
---

# train.py

Main training script for nanoGPTv2. Implements the full single-run pipeline: CLI parsing, VRAM pre-flight, parameter count assertion, model/optimizer setup with `torch.compile` fallback, checkpoint resume, gradient-accumulation training loop, plateau early stopping, and contest `evaluate.py` subprocess.

## CLI Flags

```
python train.py --config <path> --model <run_name> [--kill-at-step N] [--teacher HF_MODEL]
```

| Flag            | Required | Description                                                                      |
|-----------------|----------|----------------------------------------------------------------------------------|
| `--config`      | Yes      | Path to config `.py` module (e.g. `configs/exploration_runs.py`)                |
| `--model`       | Yes      | `run_name` to look up in `EXPLORATION_RUNS` or `ABLATION_RUNS`                  |
| `--kill-at-step`| No       | Raise `KeyboardInterrupt` at this step (smoke-test only; valid for `shakespeare`, `stage1`, and `final` run types) |
| `--teacher`     | No       | HuggingFace model name for knowledge distillation (requires ≥ 20 GB VRAM)       |

## Training Pipeline Flow

### 1. Parameter count assertion
Instantiates `GPT(config)` on CPU and asserts `n_params <= 100_000_000`. Aborts before any GPU allocation if the limit is exceeded.

For `local_test` run type, a **two-sided assertion** is applied: `90_000_000 <= n_params <= 100_000_000`. This catches under-parameterized configs (e.g. incorrect weight tying) as well as over-limit configs.

### 2. Knowledge distillation VRAM guard
If `--teacher` is provided: checks total GPU VRAM; exits with error if < 20 GB. Otherwise loads the teacher with `AutoModelForCausalLM.from_pretrained()`.

### 3. Run directory setup
Creates `runs/<run_name>/`, writes `config.json`, and copies `model.py` into the run directory for archival.

### 4. Model and optimizer setup

- Instantiates `GPT(config)`, casts to `bfloat16`, moves to GPU.
- Attempts `torch.compile`: runs a probe forward pass (`batch=1, seq=16`) to trigger compilation eagerly. If the probe succeeds, uses the compiled model. If it fails, writes the traceback to `runs/<run_name>/compile_error.log`, prints a single warning, and falls back to the uncompiled model.
- Builds optimizers from `raw_model` (shared parameter storage with compiled model):
  - `config["optimizer"] == "muon"` → `make_optimizer_groups(raw_model, ...)` → `(Muon, AdamW)` tuple
  - otherwise → `torch.optim.AdamW(raw_model.parameters(), betas=(0.9, 0.95), eps=1e-8)`
- **Param-group startup summary**: after optimizer construction, prints a table listing each param group name, number of parameters, and whether it is under Muon or AdamW. Logged to stdout only (not CSV).

### 5. VRAM pre-flight heuristic
Before starting, estimates peak training VRAM using `activation_gb ≈ (bs/8) * 1.23 GB` plus cross-entropy tensor overhead. If the estimate exceeds 75% of free VRAM, reduces `batch_size` to 16 (then 8 if still too large) and compensates with proportionally larger `grad_accum`.

### 6. Checkpoint resume
If `runs/<run_name>/checkpoint.pt` exists, loads model and optimizer state dicts, restores `start_step` and `tokens_seen`. If the checkpoint contains `"train_loader_state"`, the data loader position is also restored inside `_run_training_loop` after the loader is constructed. A confirmation line is printed:
```
Resumed data loader: shard_idx=<N>, pos=<P>
```

### 7. Token budget and wall-clock termination

- `token_budget` (optional config key): if present, `total_steps = token_budget // (batch_size * grad_accum * seq_len)`.
- If `token_budget` is absent, `total_steps = 10^9` (effectively infinite) and the run is terminated by wall-clock time instead.
- `max_minutes` config key: if set, the training loop checks elapsed wall time at the start of each step and stops cleanly when `elapsed >= max_minutes * 60`. On wall-clock stop, the final checkpoint and val evaluation are still performed.

### 8. LR schedule
Cosine decay with linear warmup via `get_lr()`:

- Warmup: linear ramp from 0 → `max_lr` over `actual_warmup` steps
- `actual_warmup = min(max(warmup_iters, 10% of total_steps), total_steps)`
- Decay: cosine from `max_lr` → `min_lr` after warmup
- Flat `min_lr` floor once `step >= total_steps`

**Per-optimizer LR scheduling**: when Muon is active, `muon_lr` and `adamw_lr` are scheduled independently. Both use the same cosine ratio (computed from a shared `total_steps` and `warmup_steps`), but are scaled from their respective `max_lr` values. This means the Muon and AdamW groups can have different absolute learning rates while tracking the same decay curve.

**WSD schedule** (`lr_schedule="wsd"`): an alternative three-phase schedule activated by setting `lr_schedule: "wsd"` in the config. The default is `"cosine"`; all existing runs are unaffected.

| Phase   | Step range                              | LR behaviour                        |
|---------|-----------------------------------------|-------------------------------------|
| Warmup  | `[0, warmup_steps)`                     | Linear 0 → 1.0 (same as cosine)    |
| Stable  | `[warmup_steps, decay_start)`           | Hold at 1.0                         |
| Decay   | `[decay_start, total_steps)`            | Cosine from 1.0 → `min_lr_ratio`   |

`decay_start = total_steps * (1 - wsd_decay_frac)`. Config keys:

| Key               | Default | Description                                           |
|-------------------|---------|-------------------------------------------------------|
| `lr_schedule`     | `"cosine"` | Set to `"wsd"` to activate the WSD schedule       |
| `wsd_decay_frac`  | `0.2`   | Fraction of total steps devoted to the decay phase    |
| `min_lr_ratio`    | —       | Set to `0.0` in `production_v2` for a hard decay to zero |

### 9. Training loop (per step)

1. Wall-clock check: if `max_minutes` is set and elapsed time >= limit, stop cleanly.
2. Check `--kill-at-step`
3. Update LR on all param groups (each optimizer group scheduled independently)
4. Zero gradients
5. `grad_accum` micro-steps: forward pass in `bfloat16` autocast → CE loss (+ 0.5 * KL if distillation) → scale by `1/grad_accum` → `loss.backward()`
6. `clip_grad_norm_(model.parameters(), grad_clip)`
7. Optimizer step(s)
8. Accumulate `tokens_seen += batch_size * grad_accum * seq_len`
9. Track throughput (tokens/sec)
10. **Per-step CSV log**: `CsvLogger.log()` is called every step with `train_loss` and `step_time_ms`; `val_loss` and `val_ppl` are omitted (empty string) on non-val steps.

**Step-10 assertions** (run once, at step 10):
- `param.dtype == torch.bfloat16` for all model parameters
- Compile status matches expectation (compiled if `torch.compile` probe succeeded)
- Throughput >= 1,000 tokens/sec (sanity check against pathological slowdowns)
- Failures raise `AssertionError` and abort the run.

### CSV Logger Initialization
Before creating `CsvLogger`, `train.py` sets `is_resuming = False` and flips it to `True` inside the checkpoint load block. If `not is_resuming`, any existing `train_log.csv` in the run directory is deleted before `CsvLogger` is constructed. This ensures fresh runs start with a clean file. Resumed runs leave the existing CSV intact and append new rows.

### 10. Val evaluation
Run every `eval_interval` steps (config key, default 250) and at the final step. Full single pass over val loader (up to `max_batches=200`). Logs to CSV via `CsvLogger`. Prints step/loss/ppl/tps to stdout.

**Throughput stall detection**: if the last 2 measured tokens/sec values are both < 100, fires a notification and raises `RuntimeError`.

**Plateau detection** (stage2 / ablation / final run types only; `local_test` excluded):
- `val_ppl` must improve by > 0.01 vs best seen to reset the counter
- Counter increments by `eval_interval` on each non-improving val evaluation
- Triggers early stop when `plateau_counter >= 700` (i.e., 3 consecutive non-improving evaluations at default interval)
- Counter persists across resume via `RunState`
- **`plateau_patience` config override**: if `plateau_patience` is set in the config dict, it replaces the default threshold of 700. The effective trigger condition becomes `plateau_counter >= plateau_patience`. Default remains `700` if the key is absent.

### 11. Checkpointing
Saved every 500 steps (mid-run) and at end of training (final).

**Retention policy**: keep latest mid-run checkpoint + final only. Previous mid-run checkpoint is deleted on each new mid-run save.

| File                         | Description                              |
|------------------------------|------------------------------------------|
| `checkpoint_step{N}.pt`      | Latest mid-run checkpoint                |
| `checkpoint_final.pt`        | Final checkpoint after training completes|
| `checkpoint.pt`              | Always a copy of the most recent file    |

**Checkpoint dict keys** (as of 2026-05-18):
- `model_state_dict`, `optimizer_state`, `config`, `step`, `tokens_seen`, `val_ppl`
- `train_loader_state`: `{"shard_idx": int, "pos": int}` — position of the next unconsumed batch; `None` if no loader was passed (old callers). Used to restore the data loader on resume so training does not replay already-consumed data.

**SIGINT / SystemExit flush**: the training loop is wrapped in `try/except (KeyboardInterrupt, SystemExit)`. On interrupt, an emergency mid-run checkpoint is saved (with loader state), `run_state.status` is set to `"interrupted"`, and the exception is re-raised so the process terminates. The normal post-loop final checkpoint is **not** written on interrupt.

### 12. OOM fallback
`torch.cuda.empty_cache()` is called before the training loop starts to clear VRAM fragmentation from prior runs.

If `torch.cuda.OutOfMemoryError` or `torch.AcceleratorError` (OOM variant) is raised, retries with progressively smaller batch sizes:

| Tier | batch_size | grad_accum |
|------|-----------|------------|
| 1    | 16        | 8          |
| 2    | 8         | 16         |
| 3    | 4         | 32         |

Re-raises if already at `batch_size < 4`. Non-OOM `AcceleratorError`s are re-raised immediately. Each reduction is logged to stdout and saved to `run_state.json`.

### 13. Contest evaluate.py subprocess
After a completed run (not Shakespeare smoke tests), runs:
```
python ../nanoGPT/evaluate.py --model_dir runs/<run_name>/ --data ../nanoGPT/data/fineweb-edu/val.bin
```
Prints stdout/stderr from the subprocess. Skipped if `val.bin` does not exist.

## run_type="production"

The `production` run type (used by `production_2b`) behaves as follows:
- Plateau detection is **inactive** (plateau only activates for `stage2`, `ablation`, `final`)
- `--kill-at-step` is allowed (added to the guard allowlist for smoke testing)
- Contest `evaluate.py` fires at end of completed run (not skipped like `local_test`)
- Parameter count assertion is **one-sided** (`n_params <= 100_000_000`) — same as non-local-test runs

## Error Handling

- **KeyboardInterrupt / SystemExit** (in `_run_training_loop`): saves emergency checkpoint with loader state, sets `run_state.status = "interrupted"`, re-raises. The higher-level `main()` `except KeyboardInterrupt` handler then prints the step number and propagates to the orchestrator.
- **Unexpected exception**: writes `runs/<run_name>/NEEDS_ATTENTION.txt` with traceback and recovery instructions, fires Windows toast notification (via `winotify`), marks run as `failed` in `run_state.json`, re-raises.

## Public Functions

### `get_lr(step, warmup_steps, total_steps, max_lr, min_lr) -> float`
Returns the learning rate for a given step according to the cosine-with-warmup schedule.

### `load_config(config_path, model_name) -> dict`
Dynamically imports a config `.py` file and returns the `RunConfig` dict matching `model_name`. Searches `EXPLORATION_RUNS` then `ABLATION_RUNS`.

### `train(config, kill_at_step, teacher_name) -> None`
Full training pipeline entry point. Called by `main()` after CLI parsing.

### `send_notification(title, message, run_dir) -> None`
Fires a Windows toast notification via `winotify`. On failure, writes `NEEDS_ATTENTION.txt` and prints a warning.

## Example Commands

```bash
# Full training run
python train.py --config configs/exploration_runs.py --model stage1_baseline

# Smoke test (kill after 50 steps, verify checkpoint is written)
python train.py --config configs/exploration_runs.py --model stage1_baseline --kill-at-step 50

# Shakespeare debug
python train.py --config configs/exploration_runs.py --model shakespeare
```
