---
title: U-Net skip stack imbalance for odd n_layer
type: learning
source_files: model.py
last_updated: 2026-05-20
---

The U-Net skip connection logic uses `i < n_layer // 2` (floor division) to decide when to push encoder block outputs onto the skip stack. The original pop condition used the same floor threshold: `i >= n_layer // 2`. For even `n_layer` this is balanced — there are exactly `n_layer // 2` pushes and `n_layer // 2` pops. For odd `n_layer`, however, floor division makes the counts asymmetric: there are `n_layer // 2` pushes but `n_layer - n_layer // 2 = ceil(n_layer / 2)` pops — one more pop than there are items pushed. The stack empties before the last pop completes, causing an `IndexError` at runtime.

Concrete example: with `n_layer=23`, `floor(23/2) = 11`. Blocks 0–10 push (11 pushes total). Blocks 11–22 pop (12 pops total). The stack is exhausted after block 21's pop, and block 22's pop crashes with an empty-stack `IndexError`.

Fix: change the pop condition (and the `is_decoder` flag in `Block.__init__`) from `i >= n_layer // 2` to `i >= (n_layer + 1) // 2` (ceiling division). This makes the number of pops equal to `n_layer - ceil(n_layer / 2) = floor(n_layer / 2)`, matching the push count exactly. The middle block for odd `n_layer` (block 11 for `n_layer=23`) falls into neither the encoder nor the decoder half and operates as a standalone bottleneck block with no skip partner. For even `n_layer`, `ceil(n/2) == floor(n/2)`, so the behavior is completely unchanged.
