---
title: run_exploration
type: module
source_files: run_exploration.py
last_updated: 2026-04-30
---

# run_exploration.py

Orchestrates the full System-1 exploration pipeline: Shakespeare smoke test,
seven Stage-1 identification runs, Stage-2 config generation, and three
cumulative Stage-2 combination runs. Also exposes targeted single-run dispatch.

---

## CLI

```
python run_exploration.py                    # full pipeline (4 stages)
python run_exploration.py --model <name>     # run one config by name
python run_exploration.py --help-models      # list all valid model names
```

Valid `--model` values come from `configs/exploration_runs.py` plus (when
generated) `configs/stage2_generated.json`.

---

## Module-level constants

| Name | Value | Purpose |
|------|-------|---------|
| `PREVIOUS_BEST_PPL` | `49.47` | Benchmark PPL from previous iteration (modern arch + AdamW @ 500M tokens) |
| `STAGE1_MODIFICATIONS` | dict | Maps each `stage1_*` run name to its hyperparameter override dict |
| `STAGE1_SHORT_NAMES` | dict | Maps each `stage1_*` run name to its abbreviated token (used in stage2 run_names) |

---

## Public functions

### `get_final_val_ppl(run_name: str) -> float | None`
Reads `runs/<run_name>/run_state.json`. Returns `best_val_ppl` if the run
status is `'completed'` or `'early_stopped'`; returns `None` otherwise.

### `run_one(config_path: str, model_name: str) -> bool`
Launches `python train.py --config <config_path> --model <model_name>` as a
subprocess. Reads `run_state.json` after the process exits; returns `True` if
status is `'completed'` or `'early_stopped'`. Falls back to subprocess return
code if the state file is absent.

### `run_stage2_one(model_name: str) -> bool`
Thin wrapper around `run_one` that always uses `configs/stage2_runs.py`.

### `get_all_model_names() -> list[str]`
Returns all run names from `EXPLORATION_RUNS` plus any names in
`configs/stage2_generated.json` (if the file exists).

### `run_single(model_name: str) -> None`
Validates the model name against `get_all_model_names()`, selects the correct
config path (`configs/stage2_runs.py` for `stage2_*` names, otherwise
`configs/exploration_runs.py`), and calls `run_one`. Exits with code 1 on
unknown names or missing stage2 JSON.

### `generate_stage2_configs() -> list[dict]` — Task 20
1. Reads `best_val_ppl` from all completed Stage-1 modification runs.
2. Computes `improvement = baseline_ppl − run_ppl` (positive = better).
3. Sorts by improvement descending; takes top-3.
4. Builds three cumulative RunConfig dicts (`stage2_<short1>`,
   `stage2_<short1>_<short2>`, `stage2_<short1>_<short2>_<short3>`).
   Each config inherits the `stage1_baseline` config, overrides with all
   cumulative modifications, sets `run_type='stage2'`,
   `token_budget=150_000_000`, `warmup_iters=50`.
5. Writes `configs/stage2_generated.json` and `configs/stage2_runs.py`.
6. Returns the list of three dicts.

Raises `RuntimeError` if `stage1_baseline` has not completed.

### `write_exploration_results(stage2_configs: list[dict], baseline_ppl: float) -> None` — Task 21
Writes `EXPLORATION_RESULTS.md` containing:
- A ranked Stage-1 Markdown table (ascending PPL) with a `Selected` column
  marking the top-3 modifications that entered Stage-2.
- A Stage-2 Markdown table comparing each run's PPL against `PREVIOUS_BEST_PPL`.

### `run_full_pipeline() -> None`
Runs the four pipeline stages sequentially:
1. Shakespeare smoke test (aborts on failure).
2. Seven Stage-1 runs; `plot.py` called after each completed run.
   - **Skip logic**: if `runs/<name>/run_state.json` shows `status == "completed"` or `"early_stopped"`, skips training and only re-runs `plot.py` if the output PNGs are missing.
   - **Failure handling**: if a run fails (`run_one()` returns False), prints a warning and continues to the next run instead of stopping the pipeline.
3. `generate_stage2_configs()` + prints ranking table to stdout.
4. Three Stage-2 runs; `plot.py` called after each.

Calls `write_exploration_results()` at the end.

### `main() -> None`
Argument parser entry point. Dispatches to `run_single`, `--help-models` list,
or `run_full_pipeline` based on CLI flags.

---

## Output artefacts

| Path | Produced by | Content |
|------|-------------|---------|
| `configs/stage2_generated.json` | `generate_stage2_configs` | JSON array of 3 Stage-2 RunConfig dicts |
| `configs/stage2_runs.py` | `generate_stage2_configs` | Auto-generated Python module; exposes `EXPLORATION_RUNS` by loading the JSON |
| `EXPLORATION_RESULTS.md` | `write_exploration_results` | Stage-1 ranking table + Stage-2 results vs previous best PPL |
| `outputs/<name>_loss_curve.png` | `plot.py` subprocess | Per-run loss curve |
| `outputs/<name>_ppl_curve.png` | `plot.py` subprocess | Per-run PPL curve |

---

## Stage-2 naming convention

Stage-2 run names are built by joining the short tokens of the top-3
modifications in rank order, prefixed with `stage2_`:

```
stage2_muon               # baseline + muon (rank 1)
stage2_muon_rope          # baseline + muon + rope (ranks 1–2)
stage2_muon_rope_swiglu   # baseline + muon + rope + swiglu (ranks 1–3)
```

The actual short tokens depend on Stage-1 results and will differ across runs.
