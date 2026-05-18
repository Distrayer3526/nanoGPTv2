---
title: data_loader
type: module
source_files: data_loader.py
last_updated: 2026-05-18
---

# data_loader.py

Handles all data I/O for both Shakespeare and FineWeb-edu datasets.

## Top-level helpers

### `ensure_shakespeare_bin() -> Path`
Downloads tinyshakespeare from karpathy/char-rnn (if not cached), tokenises with tiktoken GPT-2 BPE, and writes `data/shakespeare/shakespeare.bin` as a raw uint16 binary. Idempotent — skips download if the `.bin` already exists.

### `load_shakespeare_split(split: str) -> np.ndarray`
Returns a read-only memory-mapped uint16 numpy array for `"train"` (90%) or `"val"` (10%) slices of the Shakespeare bin.

### `load_fineweb_shards(split: str = "train") -> list[Path]`
Returns sorted list of `../nanoGPT/data/fineweb-edu/shard_*.bin` paths (train) or `[val.bin]` (val). Raises `FileNotFoundError` if nothing is found.

## DataLoader

Infinite (train) or single-pass (val) token-chunk loader.

```python
loader = DataLoader(
    data_paths=[Path("data/shakespeare/train.bin")],
    batch_size=32,
    seq_len=1024,
    device=torch.device("cuda"),
    is_val=False,
)
x, y = loader.next_batch()   # shape (32, 1024), dtype torch.long
loader.reset()               # restart val pass
loader.tokens_exhausted      # True when val fully consumed
```

Data is always memory-mapped (`np.memmap`, dtype=uint16, mode='r') — never loaded into RAM.

For multi-shard FineWeb-edu: cycles through shards in sorted order, wrapping on exhaustion (train) or setting `tokens_exhausted=True` (val).

Batches are assembled as:
- `x[i] = data[pos : pos+seq_len]`
- `y[i] = data[pos+1 : pos+seq_len+1]`

## Loader state serialization

`DataLoader` exposes two methods for checkpoint-safe position tracking. These are intended for the **train loader only** — the val loader does not expose them and always restarts from shard 0 on `reset()`.

### `get_state() -> dict`
Returns the position of the **next batch to consume** as a dict:
```python
{"shard_idx": int, "pos": int}
```
Captures `_shard_idx` and `_pos` as they stand *before* the next `next_batch()` call. Calling `get_state()` followed immediately by `set_state()` is equivalent to never having interrupted — the next `next_batch()` returns the same data.

### `set_state(state: dict) -> None`
Restores the loader to the recorded position. Re-memmaps the shard at `shard_idx` so subsequent `next_batch()` calls read from exactly `pos`. The `state` dict must have been returned by a prior `get_state()` call.

**Val loader note**: the val loader does NOT have `get_state` / `set_state`. Val evaluation always restarts from shard 0 via `reset()`.

## Factory functions

```python
train_loader = get_train_loader(config, device)
val_loader   = get_val_loader(config, device, max_batches=200)
```

Route to Shakespeare split or FineWeb-edu shards based on `config["dataset"]` (falls back to `config["run_name"]`). Shakespeare split `.bin` files (`train.bin`, `val.bin`) are written to `data/shakespeare/` on first call and reused thereafter.
