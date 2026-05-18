---
title: smoke_test
type: module
source_files: smoke_test.py
last_updated: 2026-05-17
---

# smoke_test.py

Minimal 20-step loss-descent sanity check. Verifies that a freshly constructed model can overfit slightly on a tiny batch, catching weight-tying bugs, optimizer misconfigurations, and gradient-flow regressions before a full training run.

## Purpose

Run before any Stage 2 or ablation pipeline to confirm the model+optimizer stack is wired correctly. Cheaper and faster than the Shakespeare smoke test in `train.py` (`--kill-at-step`): no data loading, no CSV logger, no checkpointing, no compile — pure forward/backward loop.

## Config

| Key         | Value  | Note                            |
|-------------|--------|---------------------------------|
| `n_layer`   | 2      | Minimal depth                   |
| `n_embd`    | 128    | Minimal width                   |
| `n_head`    | 4      | head_dim = 32                   |
| `n_kv_head` | 4      | Standard MHA (no GQA)           |
| `seq_len`   | 64     | Short sequences                 |
| `batch_size`| 4      | Fits in CPU RAM comfortably     |
| `optimizer` | `"muon"` | Full Muon+AdamW stack via `make_optimizer_groups` |

All other config keys default to project conventions (gelu MLP, learned positional embeddings, no QK-Norm, no gradient checkpointing).

## Behavior

1. Constructs `GPT(config)` on CPU (or GPU if available), casts to `bfloat16`.
2. Calls `make_optimizer_groups(model, ...)` to build Muon+AdamW optimizers.
3. Generates a fixed random token batch once; reuses it for all 20 steps.
4. Runs 20 forward+backward+step iterations.
5. Records `initial_loss` (step 0) and `final_loss` (step 19).
6. **Asserts** `final_loss < initial_loss` — loss must decrease.
7. Prints both values and exits 0 on success; exits non-zero on assertion failure.

## Output

```
smoke_test: initial_loss=10.8432  final_loss=8.1207
smoke_test: PASS
```

## Invocation

```bash
python smoke_test.py
```

No CLI flags. Exit code 0 = pass, non-zero = fail.

## Constraints

- Does not use `train.py` infrastructure (no `CsvLogger`, no `RunState`, no checkpoints).
- Does not write to `runs/`.
- No `torch.compile` — probe would slow the test unnecessarily.
- Must complete in under 10 seconds on the RTX 4050.
