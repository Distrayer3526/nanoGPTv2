---
title: Production v2 to v3 architectural pivot
type: decision
source_files: configs/production_v2.py, configs/production_v3.py
last_updated: 2026-05-20
---

# Production v2 -> v3 Architectural Pivot

production_v2 (n_layer=8, n_embd=768) plateaued at ~40 PPL around step 5,000. The hypothesis was that 8 layers was too shallow — a well-motivated change since the plan had assumed 12 layers but param count forced a reduction to 8.

production_v3 switched to n_layer=23, n_embd=512 (98.2M params) to get significantly more depth while staying under 100M. The head_dim=64 is clean for FlashAttention.

**Why:** Depth/width ratio at 8 layers is too shallow for 23 PPL target. 23 layers with smaller n_embd gives the model more representational depth.

**Result:** production_v3 broke through the 40 PPL floor but plateaued at ~38.5 PPL at step ~10,600 (~688M tokens). Two architecturally different runs hitting similar plateaus confirmed the issue is training dynamics, not architecture depth.

**How to apply:** Any further architectural changes should be secondary to fixing training dynamics (effective batch size, LR schedule).
