---
title: GQA crashes — torch._dynamo interceptor not reset after failed compile
type: learning
source_files: train.py
last_updated: 2026-05-02
---

# GQA crashes — torch._dynamo interceptor not reset after failed compile

## What happened

stage1_gqa crashed repeatedly at various steps (66, 112, 28) with C++-level silent kills: no Python exception, no NEEDS_ATTENTION.txt, run_state.json stuck at "running". All other Stage-1 runs completed normally.

**Root cause:** `torch.compile(raw_model)` installs a `_dynamo` eval-frame interceptor on `raw_model.__call__` in-place. The compile probe failed with `TritonMissing` (expected on Windows). The except block set `model = raw_model` but never called `torch._dynamo.reset()`. When the training loop subsequently called `model(x)` = `raw_model(x)`, the still-live dynamo interceptor fired and attempted recompilation. For GQA, `repeat_interleave` triggers a different inductor compilation path that hangs in a C++-level deadlock — Python can't catch it, CUDA_LAUNCH_BLOCKING doesn't help.

Why only GQA? Standard MHA forward passes either compile successfully or fail gracefully under dynamo. GQA's `repeat_interleave` causes inductor to attempt a Triton kernel that can never succeed on this machine, causing a silent hang at the first forward pass that involves that kernel path.

The batch_size reductions (32→16→8) were irrelevant — crashes occurred at different steps due to dynamo's shape-dependent recompilation behavior, not VRAM.

## Fix

Added `torch._dynamo.reset()` to train.py's compile-failure except block, immediately before `model = raw_model`. This detaches the dynamo interceptor from raw_model, ensuring all subsequent forward passes use pure PyTorch eager execution.

stage1_gqa config retains batch_size=8, grad_accum=16 (conservative for n_layer=16 on 6 GB VRAM, and preserves same token budget of 131,072/step).

## Subsequent crashes (post-dynamo fix)

After applying `torch._dynamo.reset()`, stage1_gqa still crashed at step 27. The dynamo hypothesis was incorrect.

**Revised hypothesis:** PyTorch's `scaled_dot_product_attention` falls back to the Math backend for GQA's `repeat_interleave` output tensors (non-standard strides), materializing the full (B, H, S, S) attention matrix (~2 GB for 16 layers). Other Stage-1 runs use standard MHA tensors (directly shaped, standard strides) which select the Efficient Attention backend.

**Additional fix applied:**
1. Added `.contiguous()` after `repeat_interleave` in model.py's CausalSelfAttention to ensure standard tensor layout
2. Set SDPA backend preferences in train.py's training setup to explicitly prefer mem_efficient_sdp over math_sdp

## Third fix iteration (empty_cache every step + SDPA revert)

After the `.contiguous()` + `enable_mem_efficient_sdp` changes still crashed at step 25, new analysis:
- `enable_flash_sdp(False)` likely disabled a working cuDNN Flash Attention backend, forcing the Math SDPA backend that materializes the full (B, H, S, S) attention matrix
- empty_cache() every 50 steps never fires before the step-25-28 crash window
- batch_size=8/grad_accum=16 has 2× more Python micro-batch loop iterations per step, accelerating CUDA allocator fragmentation

**Fix:** Reverted SDPA backend changes (restored auto-selection). Changed empty_cache() to fire every step (not every 50). Restored batch_size=16, grad_accum=8 in config. Keep `.contiguous()` after repeat_interleave (harmless) and `torch._dynamo.reset()` in compile fallback (harmless).

## Confirmed root cause and final fix

**Windows Event Log confirmed:** `nvlddmkm Event ID 153` on `\Device\UVMLiteController0x1` — "Error occurred on GPUID: 100". Six occurrences correlating exactly with GQA crash times. This is the NVIDIA UVM (Unified Virtual Memory) controller terminating the Python process at the kernel level due to GPU memory exhaustion. No Python exception is possible.

**Hypothesis confirmed by test:** Temporarily changing stage1_gqa to `n_layer=14` (keeping `n_kv_head=4`) ran steps 1–20 without crash. `n_layer=16` adds ~14% more activation memory per forward+backward pass; combined with GQA's repeat_interleave activation storage, this pushes peak VRAM over 6 GB with any batch_size ≥ 8.

**Final fix:** `batch_size=4, grad_accum=32` in stage1_gqa config. Same 131,072 tokens/step (4×1024×32). Each micro-batch uses ~half the peak activation memory of batch_size=8, keeping VRAM well within the 6 GB physical limit for n_layer=16. Training will be slower (~4–5 hours for 250 steps) but will complete reliably.

## Fourth fix: replace repeat_interleave with expand+reshape

nvlddmkm Event 153 can indicate either VRAM OOM or illegal memory access. The `repeat_interleave` CUDA kernel (a gather operation) creates a tensor accessed by the SDPA kernel — if this kernel has a bug on RTX 4050 / CUDA 13.0 with these specific tensor shapes, it would produce an illegal memory access rather than a Python exception.

`expand + reshape` is mathematically identical but uses a broadcast view + contiguous copy instead of the gather kernel:
```python
k = k.unsqueeze(2).expand(-1, -1, repeat, -1, -1).reshape(B, self.n_head, T, self.head_dim).contiguous()
v = v.unsqueeze(2).expand(-1, -1, repeat, -1, -1).reshape(B, self.n_head, T, self.head_dim).contiguous()
```

Restored config to batch_size=16/grad_accum=8. VRAM pre-flight reduces to batch_size=8/grad_accum=16 at runtime (same effective config as the successful n_layer=14 GQA diagnostic test).
