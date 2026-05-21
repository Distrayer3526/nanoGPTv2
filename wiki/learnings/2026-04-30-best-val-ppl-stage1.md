---
title: best_val_ppl not tracked for stage1 runs
type: learning
source_files: train.py, run_exploration.py
last_updated: 2026-04-30
---

# best_val_ppl not tracked for stage1 runs

## Bug

In `train.py`, `run_state.best_val_ppl` was only updated inside the `if plateau_active:` block. Plateau detection is disabled for stage1 run types, so `best_val_ppl` remained `inf` in `run_state.json` even though `val_ppl` was correctly written to `train_log.csv`.

## Impact

`get_final_val_ppl()` in `run_exploration.py` reads `best_val_ppl` from `run_state.json`, so it always returned `inf` for stage1 runs. Stage-2 ranking (sorted by PPL improvement magnitude) would have been completely broken — all deltas reduce to `inf - inf = undefined`.

## Fix

- **train.py**: Moved `run_state.best_val_ppl = best_val_ppl` to execute unconditionally after every val eval, outside the plateau block. Plateau counter logic unchanged.
- **run_exploration.py**: Added CSV fallback in `get_final_val_ppl()` — if `run_state` shows `inf`, reads the minimum `val_ppl` from `train_log.csv`. Guards against runs completed before the train.py fix.
