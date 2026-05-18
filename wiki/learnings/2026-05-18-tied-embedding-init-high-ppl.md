---
title: Weight-tied embedding std=1.0 causes astronomically high initial perplexity
type: learning
source_files: model.py
last_updated: 2026-05-18
---

# Tied Embedding Init Issue

## Symptom
First val_ppl at step 150 was 1.72e17 (expected <1000 for a training model).
Initial train_loss ≈ 497 nats/token (expected ≈ 10.8 for ln(50257)).

## Root Cause
model.py has no _init_weights() method. nn.Embedding uses PyTorch default
initialization: normal_(0, 1) — standard deviation 1.0 per element.

With n_embd=768 and embedding std=1.0, output logits have std ≈ √768 ≈ 27.7.
The expected CE loss for Gaussian logits with std σ is approximately:
  CE ≈ ln(K) + σ²/2 ≈ ln(50257) + 768/2 ≈ 10.8 + 384 ≈ 395–500 nats/token

Standard nanoGPT uses std=0.02 for all weights, giving logit std ≈ 0.02,
CE ≈ ln(50257) ≈ 10.8 nats/token at initialization.

## Impact
Training is functional but starts from a very poor basin. The optimizer must
first scale down the embedding weights before learning begins. Loss drops from
~497 → ~37 over 150 steps (still very high), suggesting a long burn-in period.

## Fix Required (needs user approval for model.py edit)
Add _init_weights() to GPT that initializes:
  - all nn.Linear weights: normal_(0, 0.02)
  - nn.Embedding weights: normal_(0, 0.02)
  - Residual projection weights: scaled by 1/√(2*n_layer)

Without this fix, the model will eventually converge but with a much longer
warm-up before reaching reasonable perplexity.
