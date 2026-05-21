---
title: prepare_submission
type: module
source_files: prepare_submission.py
last_updated: 2026-04-30
---

# prepare_submission.py

Copies the best ablation run's checkpoint and model artifacts to `submission/`,
and populates `submission/figures/` with all PNG plots from `outputs/`.

## Constants

```python
ABLATION_NAMES = [
    'ablation_baseline',
    'ablation_modern_arch',
    'ablation_muon',
    'ablation_full',
]
```

The list defines tie-breaking order (earlier = preferred) when two runs have
identical `best_val_ppl`.

## CLI

```
python prepare_submission.py                     # auto-select best run
python prepare_submission.py --run ablation_full # explicit run
```

`--run` (optional `str`, default `None`): run name to use. Omit to
auto-select lowest val PPL among completed/early-stopped ablation runs.

## Public Functions

### `load_run_state(run_name: str) -> dict | None`

Reads `runs/<run_name>/run_state.json` and returns the parsed dict.
Returns `None` if the file does not exist.

### `select_best_run() -> str`

Iterates `ABLATION_NAMES` in order and returns the run name whose
`best_val_ppl` is lowest, restricted to runs with `status` in
`{'completed', 'early_stopped'}`.

- `best_val_ppl` may be a float or the string `"inf"` (treated as `float('inf')`).
- Tie-breaking: earlier entry in `ABLATION_NAMES` wins.
- Raises `RuntimeError` if no qualifying run is found.

### `get_val_ppl(run_name: str) -> str`

Returns a display string for the run's `best_val_ppl`:
- `"inf"` if stored as `"inf"` or run state is missing.
- `"27.8341"` (4 decimal places) otherwise.

### `prepare_submission(run_name: str) -> None`

Copies three files from `runs/<run_name>/` to `submission/`:

| File            | Action on missing |
|-----------------|-------------------|
| `checkpoint.pt` | WARNING printed   |
| `model.py`      | WARNING printed   |
| `config.json`   | WARNING printed   |

Then copies every `*.png` from `outputs/` into `submission/figures/`.

Prints a verification command on completion.

### `main() -> None`

Argparse entry point. Resolves run name (explicit or auto), calls
`prepare_submission()`.

## Submission Layout After Running

```
submission/
    checkpoint.pt
    model.py
    config.json
    milestone_report.tex
    figures/
        <run>_loss_curve.png
        <run>_ppl_curve.png
        comparison_ppl.png
```

## Notes

- `submission/` and `submission/figures/` are created with `mkdir(parents=True, exist_ok=True)`.
- Uses `shutil.copy2` (preserves metadata).
- No hardcoded paths — all paths built with `pathlib.Path`.
