---
title: plot
type: module
source_files: plot.py
last_updated: 2026-04-30
---

# plot.py

Plotting utility for the nanoGPTv2 ablation harness. Reads `train_log.csv` files from `runs/` directories and produces per-run loss/perplexity curves and a multi-run PPL comparison chart. Uses `matplotlib` with the `Agg` (non-interactive) backend - no display required.

## Output Files

All outputs are saved to the `outputs/` directory (created if missing).

| Output file                              | Producer             | Content                                      |
|------------------------------------------|----------------------|----------------------------------------------|
| `outputs/<run_name>_loss_curve.png`      | `plot_loss_curve()`  | `train_loss` and `val_loss` vs `tokens_seen` |
| `outputs/<run_name>_ppl_curve.png`       | `plot_ppl_curve()`   | `val_ppl` vs `tokens_seen`                   |
| `outputs/comparison_ppl.png`             | `plot_comparison()`  | `val_ppl` for all runs on shared axes        |

The x-axis for all plots is **`tokens_seen`** (not step number).

## `load_log()`

```python
def load_log(run_name: str) -> list[dict]:
```

Reads `runs/<run_name>/train_log.csv` and returns a list of row dicts with all numeric fields converted from strings:

| Field           | Python type |
|-----------------|-------------|
| `step`          | `int`       |
| `tokens_seen`   | `int`       |
| `train_loss`    | `float`     |
| `val_loss`      | `float`     |
| `val_ppl`       | `float`     |
| `tokens_per_sec`| `float`     |
| `timestamp`     | `str`       |

Returns an empty list and prints a warning if the file does not exist, is empty, or contains no parseable rows. Malformed individual rows are skipped with a warning.

## `plot_loss_curve()`

```python
def plot_loss_curve(run_name: str, rows: list[dict], out_dir: Path) -> Path:
```

Plots `train_loss` (blue solid) and `val_loss` (orange dashed) on shared axes. Title: `"<run_name> - Loss Curve"`. Returns the path of the saved PNG.

## `plot_ppl_curve()`

```python
def plot_ppl_curve(run_name: str, rows: list[dict], out_dir: Path) -> Path:
```

Plots `val_ppl` (green solid). Title: `"<run_name> - Perplexity Curve"`. Returns the path of the saved PNG.

## `plot_comparison()`

```python
def plot_comparison(
    runs: list[str],
    all_rows: dict[str, list[dict]],
    out_dir: Path,
) -> Path:
```

Overlays `val_ppl` for all specified runs on shared axes. Each run gets a distinct color from matplotlib's default color cycle. Title: `"Val PPL Comparison"`. Output is always `outputs/comparison_ppl.png`. Returns the path.

Runs with no data (empty `all_rows[run_name]`) are silently skipped.

## CLI Usage

```bash
# Single run: produces loss curve + ppl curve
python plot.py --runs stage1_baseline

# Multiple runs: produces per-run curves + comparison chart
python plot.py --runs stage1_baseline stage1_rope stage1_swiglu

# Force comparison chart even for a single run
python plot.py --runs stage1_baseline --comparison
```

The `--comparison` flag forces `comparison_ppl.png` to be generated even when only one run is provided. Without it, the comparison chart is only produced when two or more runs have valid data.

## Programmatic Usage

```python
from plot import load_log, plot_loss_curve, plot_ppl_curve, plot_comparison
from pathlib import Path

out_dir = Path("outputs")
out_dir.mkdir(exist_ok=True)

rows = load_log("stage1_baseline")
plot_loss_curve("stage1_baseline", rows, out_dir)
plot_ppl_curve("stage1_baseline", rows, out_dir)

all_rows = {name: load_log(name) for name in ["stage1_baseline", "stage1_rope"]}
plot_comparison(["stage1_baseline", "stage1_rope"], all_rows, out_dir)
```
