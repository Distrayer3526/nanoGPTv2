---
title: Added _init_weights to GPT — fixes astronomically high initial PPL
type: learning
source_files: model.py
last_updated: 2026-05-18
---

# Weight Initialisation Fix

## Problem
Without _init_weights, nn.Embedding used std=1.0 default and nn.Linear used
Kaiming uniform. With n_embd=768 and tie_embeddings=True, logit std ≈ √768 ≈ 27.7,
giving initial CE ≈ 10.8 + 384 = 395–500 nats/token (val_ppl ≈ 1e17).

## Fix
Added _init_weights(module) to GPT, called via self.apply() at end of __init__.
- nn.Linear: normal_(0, 0.02); biases zeroed
- nn.Embedding: normal_(0, 0.02)
- Residual projections (c_proj, c_proj_mlp, down): std scaled by 1/sqrt(2*n_layer)
  to prevent residual-stream variance explosion with depth (GPT-2 paper convention)

After fix: wte std ≈ 0.020, initial CE ≈ ln(50257) ≈ 10.8 nats/token as expected.
Weight tying (lm_head.weight = wte.weight) still holds after apply() since init
modifies weights in-place — the alias is not broken.

## References
[[tied-embedding-init-high-ppl]] (prior diagnosis wiki page)
