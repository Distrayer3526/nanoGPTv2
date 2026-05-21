---
title: Include QK-Norm in final ablation model
type: decision
source_files: configs/exploration_runs.py, configs/ablation_runs.py
last_updated: 2026-05-01
---

# Include QK-Norm in final ablation model

## Finding

stage1_qknorm achieved **val PPL 784.77 at step 250** vs stage1_baseline's 577.65 at step 250 (794.01 — actually slightly better). QK-Norm alone does not improve perplexity; it is a training **stability** technique (prevents attention score explosion by normalizing Q and K before dot-product attention). It has no direct effect on model capacity or expressivity.

## Decision

Include `use_qk_norm=True` in the final combined ablation model. The rationale:
- QK-Norm is low-cost (two extra RMSNorm passes per attention layer, no learnable params)
- It stabilizes training at higher learning rates, enabling better convergence in the full 500M-token final run
- Combined with Muon optimizer and other modifications, it may yield indirect PPL benefits
- It is standard in modern transformer architectures (e.g., Gemma, Llama 3)

## Impact

`configs/ablation_runs.py` final run config should include `use_qk_norm=True`. This was manually decided after observing that QK-Norm is valuable to stack with other improvements even though it does not independently improve PPL.
