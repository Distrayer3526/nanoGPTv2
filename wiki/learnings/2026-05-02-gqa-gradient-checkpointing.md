---
title: GQA n_layer=16 requires gradient checkpointing on 6 GB VRAM
type: learning
source_files: model.py, configs/exploration_runs.py
last_updated: 2026-05-02
---

# GQA n_layer=16 requires gradient checkpointing on 6 GB VRAM

## What happened

The stage1_gqa run (n_layer=16, n_kv_head=4) crashed repeatedly with nvlddmkm Event ID 153 — an NVIDIA UVM controller kernel-level kill that bypasses all Python exception handling. The crash happened at step 0-1, before any Python OOM exception could be thrown.

Attempts that all failed:
- batch_size reduction (32→16→8→4)
- torch._dynamo.reset() in compile-except block
- .contiguous() after GQA repeat_interleave
- expand+reshape instead of repeat_interleave
- empty_cache every step (worsened: crashed at step 11 vs step 25)
- SDPA backend override (enable_flash_sdp=False)

Diagnostic confirmation: temporarily switching to n_layer=14 with otherwise identical config ran past step 20 without crash, confirming n_layer=16 is the root cause, not anything in the attention path.

## Root cause

n_layer=16 activation tensors during the forward pass exceed 6 GB VRAM capacity. At bfloat16 with seq_len=1024 and batch_size=8: each layer stores O(B * T * d_model) activations for the backward pass, totaling ~2.7 GB just for activations across 16 layers — which together with model parameters (~95 MB), KV tensors, gradients, and optimizer state, exceeds available VRAM.

## Fix

Gradient checkpointing: `torch.utils.checkpoint.checkpoint()` wraps each `Block` call in `GPT.forward()` when `config["gradient_checkpointing"]` is `True`. During the forward pass, intermediate activations are discarded; during the backward pass they are recomputed from saved inputs. This cuts peak activation memory ~50% at a ~1.33× FLOPs cost.

Only `stage1_gqa` has `gradient_checkpointing=True` in configs/exploration_runs.py. The feature is off-by-default (`config.get("gradient_checkpointing", False)`) for all other runs.

Implementation in `GPT.forward()`:
```python
for block in self.transformer.h:
    if self.gradient_checkpointing and self.training:
        x = checkpoint(block, x, use_reentrant=False)
    else:
        x = block(x)
```

`use_reentrant=False` is required for correctness with modern PyTorch — the reentrant variant has known issues with certain module patterns.
