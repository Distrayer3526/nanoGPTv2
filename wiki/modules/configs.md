---
title: configs
type: module
source_files: configs/production_v2.py, configs/production_v3.py, configs/exploration_runs.py, configs/ablation_runs.py, configs/stage2_runs.py, configs/base_config.py
last_updated: 2026-05-20
---

# configs/

All hyperparameter definitions live in `configs/`. Training code (`train.py`) accepts a `--config` path and a `--model` name; it never takes direct hyperparameter overrides on the CLI. Each config file exports one or both of `EXPLORATION_RUNS` and `ABLATION_RUNS` lists of `RunConfig` dicts, or defines a single production config referenced by name.

## Export Convention

Files that define multiple runs export:

```python
EXPLORATION_RUNS: list[dict] = [...]
ABLATION_RUNS:    list[dict] = [...]
```

Production configs (e.g., `production_v3.py`) define a single `CONFIG` dict and a single `RUN_NAME` string imported directly by the training command.

## `configs/base_config.py`

Defines default values shared across all runs. Production and exploration configs override specific keys.

## `configs/production_v2.py`

**Killed — superseded by production_v3.**

| Key             | Value        |
|-----------------|--------------|
| `n_layer`       | 8            |
| `n_embd`        | 768          |
| `n_head`        | 12           |
| `mlp_type`      | `"swiglu"`   |
| `bias`          | `False`      |
| `logit_softcap` | `15.0`       |
| `use_value_residual` | `True`  |
| `use_unet_skip` | `True`       |
| `lr_schedule`   | `"wsd"`      |
| `token_budget`  | 5 × 10⁹      |
| Param count     | ~95.3 M      |

Architecture stacks all five new flags introduced for production runs (no-bias, logit softcap, value residual, U-Net skip, WSD schedule). Run plateaued at ~40 PPL and was killed early. Root cause: n_layer=8 was too shallow; depth, not parameter count, was the bottleneck.

## `configs/production_v3.py`

**Currently running.**

| Key             | Value        |
|-----------------|--------------|
| `n_layer`       | 23           |
| `n_embd`        | 512          |
| `n_head`        | 8            |
| `mlp_type`      | `"swiglu"`   |
| `bias`          | `False`      |
| `logit_softcap` | `15.0`       |
| `use_value_residual` | `True`  |
| `use_unet_skip` | `True`       |
| `lr_schedule`   | `"wsd"`      |
| `token_budget`  | 5 × 10⁹      |
| Param count     | ~98.2 M      |

Deeper, narrower architecture than v2. Same five flags. Uses `n_layer=23` (odd), triggering the U-Net middle-block standalone path (ceiling-division fix). As of step ~10,600 (~688 M tokens), val_ppl ~38.5 and plateauing. Investigation indicates the plateau is a training-dynamics issue (effective batch size 65K vs speedrun's 262K+), not an architecture problem.

## `configs/exploration_runs.py`

Stage-1 exploration runs: baseline, rope, relu2, swiglu, gqa, qknorm. Exports `EXPLORATION_RUNS`.

## `configs/ablation_runs.py`

Stage-2 ablation combination runs stacking best Stage-1 improvements in descending PPL-improvement order. Exports `ABLATION_RUNS`.

## `configs/stage2_runs.py`

Additional Stage-2 runs and combination experiments.

## Notes

- `padded_vocab_size = 50304` must always be set in every config — never rely on a default.
- `local_test.py` overrides `eval_interval=150` and uses a small token budget for quick local validation.
- Never override hyperparameters via CLI flags — edit the config file.
