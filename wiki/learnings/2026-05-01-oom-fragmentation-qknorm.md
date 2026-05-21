---
title: CUDA OOM from VRAM fragmentation between sequential runs
type: learning
source_files: train.py, run_exploration.py
last_updated: 2026-05-01
---

# CUDA OOM from VRAM fragmentation between sequential runs

## What happened

`stage1_qknorm` crashed at step 151 with `torch.AcceleratorError: CUDA error: out of memory` during the `lm_head` forward pass. The VRAM pre-flight had correctly reduced to `batch_size=8, grad_accum=16`, but VRAM fragmentation accumulated across multiple consecutive ~6-hour training runs was enough to push the run over the limit at step 151.

Two secondary problems compounded the impact:
1. The OOM fallback only caught `torch.cuda.OutOfMemoryError`, not `torch.AcceleratorError` (the actual exception on this Windows/RTX 4050 platform).
2. The fallback condition was `batch_size > 16`, so it never triggered when pre-flight had already reduced to `batch_size=8`.
3. `run_exploration.py` stopped the entire pipeline on the first failed run.

## Fixes applied

### train.py
- Added `torch.cuda.empty_cache()` before the training loop starts (after model/optimizer setup) to clear fragmentation from prior runs.
- Extended the OOM fallback to catch both `torch.cuda.OutOfMemoryError` and `torch.AcceleratorError` (guarded: re-raises AcceleratorError that is not an OOM).
- Added a third tier to the OOM fallback: `batch_size 32→16→8→4`, `grad_accum 4→8→16→32`. Re-raises if already at batch_size < 4.

### run_exploration.py
- `run_full_pipeline()` now skips Stage-1 runs whose `run_state.json` shows `status == "completed"` or `"early_stopped"`. This makes restarting the pipeline safe after a partial run.
- On run failure (`run_one()` returns False), prints a warning and continues to the next run instead of stopping.
