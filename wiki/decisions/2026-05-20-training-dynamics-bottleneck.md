---
title: 38 PPL plateau is a training dynamics problem
type: decision
source_files: train.py, configs/production_v3.py
last_updated: 2026-05-20
---

# 38 PPL Plateau Is a Training Dynamics Problem

Two architecturally different runs (production_v2: 8x768, production_v3: 23x512) both plateaued at ~38-40 PPL at similar token counts. This ruled out architecture depth as the bottleneck.

Research into the modded-nanogpt speedrun identified the key gaps:

1. **Effective batch size**: We use 65,536 tokens/step (batch=4, grad_accum=16, seq=1024). The speedrun uses 262K-524K tokens/step. Small batches produce noisy gradients that prevent descent past ~38 PPL in the stable WSD phase.
2. **LR schedule**: We use WSD with cosine decay tail starting at step ~61,000. The speedrun uses a trapezoidal schedule (linear warmup -> flat -> linear cooldown starting ~60-70% of training). The cosine tail is too gentle and starts too late.
3. **Missing x0-lambdas**: The speedrun mixes the initial embedding x0 into each layer's residual stream via learned scalars. This is one of the more recent speedrun additions.
4. **ReLU^2 vs SwiGLU**: The speedrun uses ReLU^2 (same param count as SwiGLU at equivalent hidden dim) but different optimization characteristics.

**Why:** Gradient noise from small effective batch prevents escaping the ~38 PPL basin during the stable WSD phase.

**How to apply:** Next experiments should target grad_accum=64 (262K tokens/step) and muon_lr=0.02-0.03 before changing architecture further.
