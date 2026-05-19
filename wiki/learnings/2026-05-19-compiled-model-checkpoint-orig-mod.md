---
title: Compiled model checkpoint has _orig_mod. prefix on state_dict keys
type: learning
source_files: train.py
last_updated: 2026-05-19
---

# Compiled model checkpoint has _orig_mod. prefix on state_dict keys

## Problem

When `torch.compile` probe succeeds, `model = torch.compile(raw_model)` returns an `OptimizedModule`. All three `_save_checkpoint` calls in `_run_training_loop` passed `model=model`. Inside `_save_checkpoint`, `model.state_dict()` returns keys with an `_orig_mod.` prefix (e.g. `_orig_mod.transformer.h.0.attn.c_attn.weight`). On resume, `raw_model.load_state_dict(ckpt["model_state_dict"])` raised "Missing key(s)" / "Unexpected key(s)" because the raw model expects plain unprefixed keys.

A `_LazyCompileWrapper` class was defined in `train.py` with a correct `state_dict()` method that delegated to `raw_model` — but it was never instantiated and was dead code. Its existence gave a false sense of security.

## Fix

Two changes to `train.py`:

1. All three `_save_checkpoint` calls in `_run_training_loop` now pass `model=raw_model` instead of `model=model`. This ensures checkpoints always store plain state_dict keys regardless of whether compilation succeeded.

2. The resume load block strips `_orig_mod.` prefix from checkpoint keys if present, providing backward compatibility for any checkpoints saved before the fix.

## Takeaway

Always save `raw_model.state_dict()`, never `compiled_model.state_dict()`. `torch.compile` wraps the module in an `OptimizedModule` that pollutes state_dict keys; the compiled wrapper is not portable across restarts or machines.
