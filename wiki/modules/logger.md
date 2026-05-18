---
title: logger
type: module
source_files: logger.py
last_updated: 2026-05-18
---

# logger.py

Provides two classes for run bookkeeping.

## CsvLogger

Append-mode CSV writer. File is created with a header on first open; subsequent opens append rows.

**Columns (7-column schema):** `step`, `tokens_seen`, `train_loss`, `step_time_ms`, `tokens_per_sec`, `val_loss`, `val_ppl`

`step_time_ms` records wall-clock milliseconds for the training step (forward + backward + optimizer). `tokens_per_sec` follows immediately after `step_time_ms`. `val_loss` and `val_ppl` are at the end. The `timestamp` column has been removed.

**Optional val fields:** `val_loss` and `val_ppl` are `Optional[float]`. On non-val steps they are written as empty string (`""`), keeping the CSV well-formed for downstream readers that must handle sparse val data.

**Constraint:** `val_ppl` is always recomputed as `math.exp(val_loss)` in `log()` when `val_loss` is provided — the caller-supplied value is ignored. This guarantees the 4-decimal-place identity at all times.

```python
logger = CsvLogger(run_dir / "train_log.csv")

# Every step (train_loss + timing only):
logger.log(step, tokens_seen, train_loss, step_time_ms)

# Val steps (all fields):
logger.log(step, tokens_seen, train_loss, step_time_ms, tokens_per_sec=tps, val_loss=v_loss, val_ppl=v_ppl)

rows = logger.read_rows()   # list[dict] of raw strings
```

**Signature:**
```python
def log(
    self,
    step: int,
    tokens_seen: int,
    train_loss: float,
    step_time_ms: float,
    tokens_per_sec: float = 0.0,
    val_loss: Optional[float] = None,
    val_ppl: Optional[float] = None,
) -> None: ...
```

## RunState

Wraps `run_dir/run_state.json`. All fields are plain Python attributes.

**Fields:**
- `run_name: str`
- `status: str` — `"pending"` | `"running"` | `"completed"` | `"early_stopped"` | `"failed"`
- `current_step: int`
- `tokens_seen: int`
- `last_checkpoint: str` — path string or empty
- `best_val_ppl: float` — init `float('inf')`; serialised as `"inf"` in JSON
- `plateau_counter: int`
- `started_at: str` — ISO-8601 UTC
- `completed_at: str | None`

**Key methods:**
```python
state = RunState(run_dir, run_name)       # fresh, not saved
state.save()                              # writes run_state.json
state = RunState.load(run_dir)            # raises FileNotFoundError if missing
state = RunState.load_or_create(run_dir, run_name)  # safe upsert
```
