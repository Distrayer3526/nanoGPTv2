---
title: run_ablations
type: module
source_files: run_ablations.py
last_updated: 2026-04-30
---

# run_ablations.py

Orchestrator for the nanoGPTv2 System-2 Ablation Pipeline. Runs 4 cumulative
ablation experiments sequentially, generates per-run plots, and produces a
final PPL comparison chart.

## CLI

```
python run_ablations.py                              # full 4-run pipeline
python run_ablations.py --model ablation_baseline    # single specific run
python run_ablations.py --teacher SmolLM2-1.7B       # enable distillation (final run only)
python run_ablations.py --model ablation_full --teacher SmolLM2-1.7B
python run_ablations.py --help
```

### Arguments

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `None` | Run one specific ablation config by `run_name`. Must be one of the 4 valid names (see below). |
| `--teacher` | `None` | Teacher model identifier for distillation in `ablation_full` (e.g. `SmolLM2-1.7B`). Requires ≥20 GB VRAM. Silently ignored for any other run. |

## Ablation Run Order

Configs are defined in `configs/ablation_runs.py` as `ABLATION_RUNS` (list of RunConfig dicts).

| # | `run_name` | Changes vs previous |
|---|-----------|---------------------|
| 1 | `ablation_baseline` | Plain baseline: GeLU, learned pos emb, AdamW, 150 M tokens |
| 2 | `ablation_modern_arch` | + RoPE positional embeddings |
| 3 | `ablation_muon` | + Muon optimizer (`max_lr=0.02`, `min_lr=0.002`) |
| 4 | `ablation_full` | + 500 M-token budget; optional distillation via `--teacher` |

## Public Functions

### `run_one_ablation(model_name, teacher=None) -> bool`

Runs `train.py --config configs/ablation_runs.py --model <model_name>` as a
subprocess. Appends `--teacher <teacher>` if provided.

After the subprocess exits, reads `runs/<model_name>/run_state.json` to
determine the true outcome. Returns `True` if status is `completed` or
`early_stopped`; `False` otherwise. Falls back to exit code if the state file
is absent.

### `get_final_val_ppl(run_name) -> float | None`

Reads `best_val_ppl` from `runs/<run_name>/run_state.json`. Returns `None`
if the file is missing, or if the run status is not `completed` or
`early_stopped`. Returns `float('inf')` if the stored value is the string
`"inf"`.

### `run_full_pipeline(teacher=None) -> None`

Iterates all 4 ablation names from `ABLATION_RUNS` in order:
1. Calls `run_one_ablation(name, teacher=run_teacher)` — teacher forwarded
   **only** to `ablation_full`.
2. Prints a warning (does not abort) if a run fails.
3. Calls `plot.py --runs <name>` immediately after each run.
4. After all runs, collects successful run names and calls
   `plot.py --runs <names...> --comparison` if ≥ 2 succeeded.
5. Prints a summary table: run name, Val PPL, status.

### `run_single(model_name, teacher=None) -> None`

Validates `model_name` against the known set; exits with code 1 if invalid.
Calls `run_one_ablation` then `plot.py --runs <model_name>`. Prints a warning
if the run did not succeed.

### `main() -> None`

CLI entry point. Parses `--model` and `--teacher`; dispatches to `run_single`
or `run_full_pipeline`.

## Outputs

| Path | Produced by |
|------|-------------|
| `runs/<name>/run_state.json` | `train.py` (read by this module) |
| `outputs/<name>_loss_curve.png` | `plot.py --runs <name>` |
| `outputs/<name>_ppl_curve.png` | `plot.py --runs <name>` |
| `outputs/comparison_ppl.png` | `plot.py --runs ... --comparison` |

## Error Handling

- A failed run prints a `WARNING` and execution continues with the next run.
- Single-run mode (`--model`) exits 1 for an unknown model name.
- `--teacher` on any run other than `ablation_full` is silently ignored (by
  design — the caller may pass it globally and only the final run uses it).
