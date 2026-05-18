"""
data_loader.py — Data loading for nanoGPTv2 ablation harness.

Provides:
  - ensure_shakespeare_bin(): download + tokenise tinyshakespeare if not cached
  - load_shakespeare_split(): memory-mapped uint16 array for train/val splits
  - load_fineweb_shards(): sorted list of fineweb-edu shard paths
  - DataLoader: infinite (train) or finite (val) token-chunk loader
  - get_train_loader() / get_val_loader(): factory helpers used by train.py
"""

import math
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
import tiktoken

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/"
    "data/tinyshakespeare/input.txt"
)
_SHAKESPEARE_DIR = Path("data") / "shakespeare"
_SHAKESPEARE_BIN = _SHAKESPEARE_DIR / "shakespeare.bin"

# Train/val split ratio for Shakespeare (90 % / 10 %)
_TRAIN_RATIO = 0.9

# Relative path from project root to the nanoGPT reference data directory.
_FINEWEB_DIR = Path("..") / "nanoGPT" / "data" / "fineweb-edu"


# ---------------------------------------------------------------------------
# Shakespeare helpers
# ---------------------------------------------------------------------------


def ensure_shakespeare_bin() -> Path:
    """Download tinyshakespeare and tokenise it to data/shakespeare/shakespeare.bin.

    Uses the tiktoken GPT-2 BPE tokeniser. Saves the token IDs as a uint16
    numpy array via ``.tofile()`` (little-endian binary, no header).

    Skips the download and tokenisation step if the ``.bin`` file already
    exists.

    Returns:
        Path to the ``.bin`` file (``data/shakespeare/shakespeare.bin``).
    """
    if _SHAKESPEARE_BIN.exists():
        return _SHAKESPEARE_BIN

    # Create directory if needed.
    _SHAKESPEARE_DIR.mkdir(parents=True, exist_ok=True)

    raw_txt = _SHAKESPEARE_DIR / "input.txt"

    # Download the raw text if not already cached locally.
    if not raw_txt.exists():
        print(f"Downloading tinyshakespeare from {_SHAKESPEARE_URL} …")
        urllib.request.urlretrieve(_SHAKESPEARE_URL, raw_txt)
        print(f"Saved to {raw_txt}")

    # Tokenise with GPT-2 BPE.
    print("Tokenising with tiktoken GPT-2 BPE …")
    enc = tiktoken.get_encoding("gpt2")
    text = raw_txt.read_text(encoding="utf-8")
    token_ids = enc.encode_ordinary(text)
    arr = np.array(token_ids, dtype=np.uint16)

    # Write as raw binary (uint16, native byte order — matches np.memmap reads).
    arr.tofile(_SHAKESPEARE_BIN)
    print(f"Wrote {len(arr):,} tokens to {_SHAKESPEARE_BIN}")

    return _SHAKESPEARE_BIN


def load_shakespeare_split(split: str) -> np.ndarray:
    """Load shakespeare data for the train (90 %) or val (10 %) split.

    Ensures the binary file exists before attempting to load it.

    Args:
        split: ``"train"`` or ``"val"``.

    Returns:
        A read-only memory-mapped uint16 numpy array containing the token IDs
        for the requested split.

    Raises:
        ValueError: If ``split`` is not ``"train"`` or ``"val"``.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got '{split}'")

    ensure_shakespeare_bin()

    # Memory-map the full file then slice out the split.
    full = np.memmap(_SHAKESPEARE_BIN, dtype=np.uint16, mode="r")
    n_train = int(len(full) * _TRAIN_RATIO)

    if split == "train":
        return full[:n_train]
    else:
        return full[n_train:]


# ---------------------------------------------------------------------------
# FineWeb-edu helpers
# ---------------------------------------------------------------------------


def load_fineweb_shards(split: str = "train") -> list[Path]:
    """Return a sorted list of fineweb-edu shard paths.

    Train shards live at: ``../nanoGPT/data/fineweb-edu/shard_*.bin``
    Validation data lives at: ``../nanoGPT/data/fineweb-edu/val.bin``

    Args:
        split: ``"train"`` (default) or ``"val"``.

    Returns:
        Sorted list of Path objects for the matching shard files.

    Raises:
        FileNotFoundError: If no matching shard files are found.
        ValueError: If ``split`` is not ``"train"`` or ``"val"``.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got '{split}'")

    if split == "val":
        val_path = _FINEWEB_DIR / "val.bin"
        if not val_path.exists():
            raise FileNotFoundError(
                f"FineWeb-edu val shard not found: {val_path}"
            )
        return [val_path]

    # Train: glob for all shard_*.bin files.
    shards = sorted(_FINEWEB_DIR.glob("shard_*.bin"))
    if not shards:
        raise FileNotFoundError(
            f"No FineWeb-edu training shards found in {_FINEWEB_DIR}. "
            "Run the data preparation script first."
        )
    return shards


# ---------------------------------------------------------------------------
# DataLoader
# ---------------------------------------------------------------------------


class DataLoader:
    """Infinite data loader for training; finite (one-pass) for validation.

    Yields ``(x, y)`` pairs of shape ``(batch_size, seq_len)`` where ``x`` is
    input token IDs and ``y`` is the next-token targets (shifted by one).

    For multi-shard FineWeb-edu data the loader cycles through shards in order,
    wrapping back to the first shard when the last one is exhausted.

    For validation (``is_val=True``) the loader iterates once through all
    supplied data files. Callers should check the ``tokens_exhausted`` property
    (or catch ``StopIteration`` from ``next_batch()``) to detect the end.

    Data is never loaded into RAM — each shard is memory-mapped on demand.
    """

    def __init__(
        self,
        data_paths: list[Path],
        batch_size: int,
        seq_len: int,
        device: torch.device,
        is_val: bool = False,
    ) -> None:
        """Initialise the DataLoader.

        Args:
            data_paths: List of ``.bin`` file paths. Typically a single path
                for Shakespeare / val, or multiple shards for FineWeb-edu train.
            batch_size: Micro-batch size (number of sequences per batch).
            seq_len: Context length in tokens.
            device: PyTorch device for the returned tensors.
            is_val: When ``True`` the loader iterates once through the data
                then sets ``tokens_exhausted = True``.
        """
        if not data_paths:
            raise ValueError("data_paths must not be empty")

        self._paths: list[Path] = data_paths
        self.batch_size: int = batch_size
        self.seq_len: int = seq_len
        self._device: torch.device = device
        self.is_val: bool = is_val

        # For validation: track total tokens available so we know when to stop.
        self._total_val_tokens: int = 0
        if is_val:
            for p in self._paths:
                arr = np.memmap(p, dtype=np.uint16, mode="r")
                # Each position needs seq_len+1 tokens; we need at least one window.
                self._total_val_tokens += max(0, len(arr) - seq_len)

        self.reset()

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _load_shard(self, shard_idx: int) -> np.ndarray:
        """Memory-map and return the shard at *shard_idx*.

        Args:
            shard_idx: Index into ``self._paths``.

        Returns:
            Read-only uint16 memory-mapped numpy array.
        """
        return np.memmap(self._paths[shard_idx], dtype=np.uint16, mode="r")

    def reset(self) -> None:
        """Reset to the beginning of the data (for re-running validation).

        Safe to call on training loaders too; has no harmful side-effect.
        """
        self._shard_idx: int = 0
        self._pos: int = 0  # token offset within the current shard
        self._exhausted: bool = False
        # Eagerly load the first shard.
        self._current_shard: np.ndarray = self._load_shard(0)

        if self.is_val:
            # Count tokens consumed so far (used to detect exhaustion).
            self._val_tokens_consumed: int = 0

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the next ``(x, y)`` batch.

        For training loaders, wraps around indefinitely.
        For validation loaders, raises ``StopIteration`` once all data is consumed.

        Returns:
            Tuple of ``(x, y)`` tensors of shape ``(batch_size, seq_len)``
            with dtype ``torch.long`` on the configured device.

        Raises:
            StopIteration: (val loaders only) When all data has been consumed.
        """
        if self._exhausted:
            raise StopIteration("Validation data exhausted")

        tokens_needed = self.batch_size * self.seq_len  # tokens per batch (x part)
        x_rows: list[np.ndarray] = []
        y_rows: list[np.ndarray] = []

        for _ in range(self.batch_size):
            x_row, y_row = self._get_sequence()
            x_rows.append(x_row)
            y_rows.append(y_row)

        x = torch.tensor(np.stack(x_rows, axis=0).astype(np.int64), dtype=torch.long, device=self._device)
        y = torch.tensor(np.stack(y_rows, axis=0).astype(np.int64), dtype=torch.long, device=self._device)
        return x, y

    # ------------------------------------------------------------------
    # Internal sequence extraction
    # ------------------------------------------------------------------

    def _get_sequence(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract one (x, y) sequence from the current position.

        Advances the position by ``seq_len`` after extraction, cycling shards
        for training or marking exhaustion for validation.

        Returns:
            Tuple of ``(x_row, y_row)`` each of shape ``(seq_len,)`` as uint16
            numpy arrays.

        Raises:
            StopIteration: (val loaders only) When data is fully consumed.
        """
        shard = self._current_shard
        start = self._pos
        end = start + self.seq_len + 1  # +1 for the target shift

        if end <= len(shard):
            # Fast path: entire window fits in the current shard.
            window = np.array(shard[start:end])
            x_row = window[:-1]
            y_row = window[1:]
            self._advance_position(self.seq_len)
            return x_row, y_row

        # Slow path: window straddles a shard boundary — gather tokens across shards.
        window = self._gather_cross_shard(start, self.seq_len + 1)
        if window is None:
            # Val exhausted.
            raise StopIteration("Validation data exhausted")
        return window[:-1], window[1:]

    def _gather_cross_shard(
        self, start: int, n_tokens: int
    ) -> np.ndarray | None:
        """Collect *n_tokens* contiguous tokens starting at *start*, crossing shards.

        For training: wraps around to the next shard (or back to shard 0).
        For validation: returns ``None`` and sets ``_exhausted`` when data runs out.

        Args:
            start: Starting token offset within the current shard.
            n_tokens: Number of tokens to collect.

        Returns:
            Array of shape ``(n_tokens,)`` or ``None`` if val data is exhausted.
        """
        buf: list[np.ndarray] = []
        remaining = n_tokens
        shard_idx = self._shard_idx
        pos = start

        while remaining > 0:
            shard = self._load_shard(shard_idx) if shard_idx != self._shard_idx else self._current_shard
            available = len(shard) - pos
            take = min(available, remaining)

            if take <= 0:
                # Move to the next shard.
                shard_idx = (shard_idx + 1) % len(self._paths)
                if self.is_val and shard_idx == 0:
                    # Wrapped all val shards — exhausted.
                    self._exhausted = True
                    return None
                shard = self._load_shard(shard_idx)
                pos = 0
                available = len(shard)
                take = min(available, remaining)

            buf.append(np.array(shard[pos : pos + take]))
            remaining -= take
            pos += take

        # Update loader state to reflect consumed tokens.
        # Advance by seq_len (not seq_len+1; the +1 overlap is read-only).
        tokens_consumed = n_tokens - 1  # seq_len
        self._shard_idx = shard_idx
        # pos currently points after the last token we read; back off by 1
        # because the y target window extends one past where x ended.
        self._pos = pos - 1  # last position consumed is pos-1 for the y target

        # For simpler accounting just track from the *end* of the x window.
        # Recompute: final shard_idx + pos represent where the NEXT sequence starts.
        # We need pos to be just after the end of x (= start + seq_len).
        # Let's re-do the advance cleanly.
        self._advance_position_cross_shard(start, tokens_consumed, shard_idx)

        if self.is_val:
            self._val_tokens_consumed += tokens_consumed
            if self._val_tokens_consumed >= self._total_val_tokens:
                self._exhausted = True

        return np.concatenate(buf)

    def _advance_position(self, n: int) -> None:
        """Advance the read pointer by *n* tokens within the current shard.

        Rolls over to the next shard (or shard 0) when the end is reached.

        Args:
            n: Number of tokens to advance by.
        """
        self._pos += n
        # Check if we have moved past the usable window of the current shard.
        # The last *usable* starting position is len(shard) - seq_len - 1.
        if self._pos + self.seq_len + 1 > len(self._current_shard):
            # Move to next shard.
            next_idx = (self._shard_idx + 1) % len(self._paths)
            if self.is_val:
                if next_idx == 0:
                    # Wrapped: val exhausted.
                    self._exhausted = True
                    return
                self._val_tokens_consumed += (
                    len(self._current_shard) - self._pos
                )
            self._shard_idx = next_idx
            self._pos = 0
            self._current_shard = self._load_shard(self._shard_idx)

    def _advance_position_cross_shard(
        self, start: int, n: int, final_shard_idx: int
    ) -> None:
        """Update internal position state after a cross-shard gather.

        Sets ``_shard_idx`` and ``_pos`` to immediately after the consumed
        region (i.e., the start of the *next* sequence).

        Args:
            start: Starting position within the original shard (before crossing).
            n: Number of tokens consumed (= seq_len).
            final_shard_idx: Shard index after consuming *n* tokens.
        """
        # Walk forward from start by n tokens across shards to find the new pos.
        remaining = n
        shard_idx = self._shard_idx
        pos = start

        while remaining > 0:
            shard = (
                self._current_shard
                if shard_idx == self._shard_idx
                else self._load_shard(shard_idx)
            )
            available = len(shard) - pos
            if available <= 0:
                shard_idx = (shard_idx + 1) % len(self._paths)
                pos = 0
                continue
            take = min(available, remaining)
            remaining -= take
            pos += take
            if remaining > 0 and pos >= len(shard):
                shard_idx = (shard_idx + 1) % len(self._paths)
                pos = 0

        self._shard_idx = shard_idx
        self._pos = pos
        self._current_shard = self._load_shard(self._shard_idx)

        if self.is_val:
            self._val_tokens_consumed += n
            if self._val_tokens_consumed >= self._total_val_tokens:
                self._exhausted = True

    def get_state(self) -> dict:
        """Return the position of the next batch to consume.

        The returned dict is suitable for passing to set_state() to resume
        iteration from exactly this point. Captures ``_shard_idx`` and ``_pos``
        as they stand before the next ``next_batch()`` call.

        Returns:
            Dict with keys ``shard_idx`` (int) and ``pos`` (int).
        """
        return {"shard_idx": int(self._shard_idx), "pos": int(self._pos)}

    def set_state(self, state: dict) -> None:
        """Restore loader to the position of the next batch to consume.

        Re-memmaps the shard at the restored shard index so that the next
        call to ``next_batch()`` reads from exactly the right place.

        Args:
            state: Dict previously returned by ``get_state()``.
                Must contain keys ``shard_idx`` and ``pos``.
        """
        self._shard_idx = int(state["shard_idx"])
        self._pos = int(state["pos"])
        self._current_shard = self._load_shard(self._shard_idx)

    @property
    def tokens_exhausted(self) -> bool:
        """True when validation data has been fully consumed.

        Only meaningful when ``is_val=True``. Always ``False`` for training
        loaders.
        """
        return self._exhausted


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def get_train_loader(config: dict, device: torch.device) -> "DataLoader":
    """Get a training DataLoader for the given run config.

    Routes to Shakespeare or FineWeb-edu based on ``config['dataset']`` (or the
    presence of the key ``run_name == 'shakespeare'`` as a fallback).

    Args:
        config: RunConfig dict. Must contain ``batch_size`` and ``seq_len``.
            Optional ``dataset`` key: ``"shakespeare"`` selects the Shakespeare
            split; anything else selects FineWeb-edu shards.
        device: PyTorch device for output tensors.

    Returns:
        An infinite-cycling DataLoader for the training split.
    """
    dataset = config.get("dataset", config.get("run_name", ""))
    batch_size: int = config["batch_size"]
    seq_len: int = config["seq_len"]

    if dataset == "shakespeare":
        bin_path = ensure_shakespeare_bin()
        # For Shakespeare we directly pass the full bin; load_shakespeare_split
        # returns a memmap but DataLoader needs a Path to memmap itself.
        # Write a train-split bin if it doesn't exist.
        train_bin = _SHAKESPEARE_DIR / "train.bin"
        if not train_bin.exists():
            _write_split_bin(train_bin, "train")
        data_paths = [train_bin]
    else:
        data_paths = load_fineweb_shards("train")

    return DataLoader(data_paths, batch_size, seq_len, device, is_val=False)


def get_val_loader(
    config: dict, device: torch.device, max_batches: int = 200
) -> "DataLoader":
    """Get a validation DataLoader (up to *max_batches* batches).

    For Shakespeare: uses the shakespeare val split.
    For all other datasets: uses ``../nanoGPT/data/fineweb-edu/val.bin``.

    Args:
        config: RunConfig dict. Must contain ``batch_size`` and ``seq_len``.
        device: PyTorch device for output tensors.
        max_batches: Maximum number of batches to evaluate (unused by DataLoader
            itself — callers should iterate up to this limit).

    Returns:
        A finite (one-pass) DataLoader for the validation split.
    """
    dataset = config.get("dataset", config.get("run_name", ""))
    batch_size: int = config["batch_size"]
    seq_len: int = config["seq_len"]

    if dataset == "shakespeare":
        val_bin = _SHAKESPEARE_DIR / "val.bin"
        if not val_bin.exists():
            _write_split_bin(val_bin, "val")
        data_paths = [val_bin]
    else:
        data_paths = load_fineweb_shards("val")

    return DataLoader(data_paths, batch_size, seq_len, device, is_val=True)


# ---------------------------------------------------------------------------
# Internal: split-specific bin helpers
# ---------------------------------------------------------------------------


def _write_split_bin(dest: Path, split: str) -> None:
    """Write a Shakespeare split to its own .bin file.

    Ensures the source ``.bin`` exists then slices out the appropriate tokens
    and writes them to *dest*.

    Args:
        dest: Destination path for the split ``.bin`` file.
        split: ``"train"`` or ``"val"``.
    """
    arr = load_shakespeare_split(split)
    # np.memmap doesn't support .tofile() cleanly — copy to regular array first.
    np.array(arr, dtype=np.uint16).tofile(dest)
