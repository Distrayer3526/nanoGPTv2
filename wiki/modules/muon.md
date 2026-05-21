---
title: muon
type: module
source_files: muon.py
last_updated: 2026-04-30
---

# muon.py

Implements the Muon optimizer (MomentUm Orthogonalized by Newton-schulz) and parameter-group helpers for splitting model parameters between Muon and AdamW. Sourced from KellerJordan/modded-nanogpt; adapted for single-GPU use (no distributed operations).

## Key Constants

Newton-Schulz quintic coefficients (Bernstein & Newhouse 2024):

| Symbol | Value   | Role                                  |
|--------|---------|---------------------------------------|
| `a`    | 3.4445  | Linear coefficient in NS iteration    |
| `b`    | -4.7750 | Quadratic coefficient in NS iteration |
| `c`    | 2.0315  | Cubic coefficient in NS iteration     |

These guarantee convergence when the spectral norm of the input is in [0, 1].

## Invariants

1. Muon is only applied to parameters where `param.ndim == 2`.
2. Embeddings (`wte`, `wpe`), `lm_head`, biases, and LayerNorm/RMSNorm parameters always use AdamW.
3. No parameter may appear in both optimizer groups.

## `zeropower_via_newtonschulz5()`

```python
def zeropower_via_newtonschulz5(
    G: torch.Tensor,
    steps: int = 10,
    eps: float = 1e-7,
) -> torch.Tensor:
```

Orthogonalizes a 2-D gradient matrix via quintic Newton-Schulz iteration. Brings `G` toward an orthogonal matrix (approximate matrix square root under spectral norm).

- Operates in `float32` internally for numerical stability; output is cast back to `G.dtype`.
- Tall matrices (`m > n`) are transposed to wide form before iteration and transposed back.
- Normalizes by Frobenius norm (`/ (norm + eps)`) before iterating to keep spectral norm ≤ 1.
- The production `Muon` optimizer uses `steps=6`; the default `steps=10` is a conservative fallback.

## `Muon` class

```python
class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 6,
        eps: float = 1e-7,
    ) -> None: ...
```

Only suitable for 2-D weight tensors (Linear layer weights). `step()` asserts `g.ndim == 2` at runtime.

### `step(closure=None) -> Optional[torch.Tensor]`

Performs one Muon optimization step per parameter:

1. **Momentum accumulation**: `buf ← momentum * buf + grad`
2. **Nesterov lookahead** (if `nesterov=True`): `update_grad = grad + momentum * buf`; otherwise `update_grad = buf`
3. **Newton-Schulz orthogonalization**: `update = zeropower_via_newtonschulz5(update_grad, steps=ns_steps, eps=eps)`
4. **Aspect-ratio scaling**: `update *= max(1, rows/cols) ** 0.5` — keeps per-element RMS ≈ 1 regardless of matrix shape
5. **Parameter update**: `param ← param − lr * update`

The momentum buffer is lazily initialized to zeros on the first step.

## `_is_muon_eligible()`

```python
def _is_muon_eligible(name: str, param: torch.Tensor) -> bool:
```

Returns `True` if all three conditions hold:

1. `param.ndim == 2`
2. `name` (lowercased) does not contain any of: `wte`, `wpe`, `lm_head`, `ln_`, `norm`, `rmsnorm`
3. `name` does not end with `.bias`

## `make_optimizer_groups()`

```python
def make_optimizer_groups(
    model: nn.Module,
    muon_lr: float,
    adamw_lr: float,
    weight_decay: float,
) -> tuple[Muon, torch.optim.AdamW]:
```

Partitions all `requires_grad` parameters into exactly two groups (asserts no overlap, no omissions):

- **Muon group**: 2-D weight matrices passing `_is_muon_eligible()` — attention projections and MLP weights.
- **AdamW group**: everything else — token/positional embeddings, `lm_head`, all biases, all norm parameters. AdamW uses `betas=(0.9, 0.95)`, `eps=1e-8`.

Returns `(muon_optimizer, adamw_optimizer)`.

## Usage

```python
from muon import make_optimizer_groups

muon_opt, adamw_opt = make_optimizer_groups(
    model=raw_model,
    muon_lr=config["max_lr"],
    adamw_lr=config["max_lr"],
    weight_decay=config["weight_decay"],
)

# Training loop
muon_opt.zero_grad(set_to_none=True)
adamw_opt.zero_grad(set_to_none=True)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
muon_opt.step()
adamw_opt.step()
```

Build optimizers from `raw_model` even when using a compiled model — the compiled model and raw model share the same underlying parameter storage.
