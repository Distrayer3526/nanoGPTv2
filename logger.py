"""
logger.py — CSV training-progress logger and run_state.json manager.

Provides:
  - CsvLogger: append-mode 7-column CSV writer for per-step metrics
  - RunState: read/write wrapper around runs/<name>/run_state.json
"""

import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional


class CsvLogger:
    """Append-mode CSV logger for training progress.

    Columns: step, tokens_seen, train_loss, step_time_ms, val_loss, val_ppl,
             tokens_per_sec, timestamp

    Constraint: when val_loss is provided, val_ppl equals exp(val_loss).
    The log() method recomputes val_ppl = math.exp(val_loss) to guarantee this.
    When val_loss is None (non-validation step), val_loss and val_ppl are written
    as empty strings.
    """

    COLUMNS = [
        "step",
        "tokens_seen",
        "train_loss",
        "step_time_ms",
        "val_loss",
        "val_ppl",
        "tokens_per_sec",
        "timestamp",
    ]

    def __init__(self, log_path: Path) -> None:
        """Initialize the logger.

        Args:
            log_path: Path to the CSV file. Created (with header) if it does not exist.
                      If it already exists the logger appends without re-writing the header.
        """
        self._log_path = log_path
        # Write the header row only when creating a new file.
        if not self._log_path.exists():
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=self.COLUMNS)
                writer.writeheader()

    def log(
        self,
        step: int,
        tokens_seen: int,
        train_loss: float,
        step_time_ms: float,
        val_loss: Optional[float] = None,
        val_ppl: Optional[float] = None,
        tokens_per_sec: float = 0.0,
    ) -> None:
        """Write one row to the CSV.

        When val_loss is provided, val_ppl is recomputed as math.exp(val_loss)
        to enforce the constraint val_ppl == exp(val_loss) exactly (the supplied
        val_ppl argument is ignored).  When val_loss is None (a non-validation
        step), both val_loss and val_ppl are written as empty strings.

        Args:
            step: Current optimiser step.
            tokens_seen: Cumulative tokens consumed so far.
            train_loss: Training cross-entropy loss for this step.
            step_time_ms: Wall-clock time for this training step in milliseconds.
            val_loss: Validation cross-entropy loss, or None on non-val steps.
            val_ppl: Ignored; recomputed from val_loss when provided.
            tokens_per_sec: Measured training throughput in tokens / second.
        """
        row = {
            "step": step,
            "tokens_seen": tokens_seen,
            "train_loss": train_loss,
            "step_time_ms": step_time_ms,
            "val_loss": val_loss if val_loss is not None else "",
            "val_ppl": math.exp(val_loss) if val_loss is not None else "",
            "tokens_per_sec": tokens_per_sec,
            "timestamp": datetime.utcnow().isoformat(),
        }
        with self._log_path.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=self.COLUMNS)
            writer.writerow(row)

    def read_rows(self) -> list[dict]:
        """Return all logged rows as a list of dicts.

        Returns:
            List of dicts keyed by column name, with values as raw strings.
            Returns an empty list if the file does not yet exist.
        """
        if not self._log_path.exists():
            return []
        with self._log_path.open("r", newline="") as fh:
            reader = csv.DictReader(fh)
            return list(reader)


class RunState:
    """Manages run_state.json for a single training run.

    The JSON file is stored at ``run_dir / "run_state.json"`` and tracks
    lightweight bookkeeping that survives process restarts.

    Fields:
        run_name (str): Identifier matching the RunConfig ``run_name`` key.
        status (str): One of ``"pending"``, ``"running"``, ``"completed"``,
            ``"early_stopped"``, or ``"failed"``.
        current_step (int): Last fully-completed optimiser step.
        tokens_seen (int): Cumulative tokens consumed by the run.
        last_checkpoint (str): Path (as string) to the most-recent checkpoint
            file, or empty string if none saved yet.
        best_val_ppl (float): Lowest validation perplexity seen so far
            (used by plateau detection). Initialised to ``float('inf')``.
        plateau_counter (int): Consecutive evaluation intervals without a
            ``> 0.01`` PPL improvement vs ``best_val_ppl``.
        started_at (str): ISO-8601 UTC timestamp recorded when the run first
            transitions to ``"running"``.
        completed_at (str | None): ISO-8601 UTC timestamp when the run
            reaches a terminal status, or ``None`` while still running.
    """

    def __init__(self, run_dir: Path, run_name: str) -> None:
        """Initialise with default values (status='pending', all counters zero).

        Does NOT write to disk — call ``save()`` explicitly.

        Args:
            run_dir: Directory that will contain ``run_state.json``.
            run_name: Human-readable run identifier.
        """
        self.run_dir: Path = run_dir
        self.run_name: str = run_name
        self.status: str = "pending"
        self.current_step: int = 0
        self.tokens_seen: int = 0
        self.last_checkpoint: str = ""
        self.best_val_ppl: float = float("inf")
        self.plateau_counter: int = 0
        self.started_at: str = datetime.utcnow().isoformat()
        self.completed_at: str | None = None

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    def _to_dict(self) -> dict:
        """Return a JSON-serialisable representation of the state."""
        return {
            "run_name": self.run_name,
            "status": self.status,
            "current_step": self.current_step,
            "tokens_seen": self.tokens_seen,
            "last_checkpoint": self.last_checkpoint,
            "best_val_ppl": (
                self.best_val_ppl
                if math.isfinite(self.best_val_ppl)
                else "inf"
            ),
            "plateau_counter": self.plateau_counter,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }

    @staticmethod
    def _from_dict(run_dir: Path, data: dict) -> "RunState":
        """Reconstruct a RunState from a dict (as loaded from JSON).

        Args:
            run_dir: Directory the JSON was loaded from.
            data: Dict representation of the state.

        Returns:
            Populated RunState instance.
        """
        obj = RunState.__new__(RunState)
        obj.run_dir = run_dir
        obj.run_name = data["run_name"]
        obj.status = data["status"]
        obj.current_step = int(data["current_step"])
        obj.tokens_seen = int(data["tokens_seen"])
        obj.last_checkpoint = data.get("last_checkpoint", "")
        raw_ppl = data.get("best_val_ppl", "inf")
        obj.best_val_ppl = float("inf") if raw_ppl == "inf" else float(raw_ppl)
        obj.plateau_counter = int(data.get("plateau_counter", 0))
        obj.started_at = data.get("started_at", datetime.utcnow().isoformat())
        obj.completed_at = data.get("completed_at", None)
        return obj

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Write the current state to ``run_dir/run_state.json``.

        Creates the parent directory if necessary.
        """
        self.run_dir.mkdir(parents=True, exist_ok=True)
        state_path = self.run_dir / "run_state.json"
        with state_path.open("w") as fh:
            json.dump(self._to_dict(), fh, indent=2)

    @classmethod
    def load(cls, run_dir: Path) -> "RunState":
        """Load state from ``run_dir/run_state.json``.

        Args:
            run_dir: Directory containing ``run_state.json``.

        Returns:
            Populated RunState instance.

        Raises:
            FileNotFoundError: If ``run_state.json`` does not exist.
        """
        state_path = run_dir / "run_state.json"
        if not state_path.exists():
            raise FileNotFoundError(
                f"run_state.json not found in {run_dir}"
            )
        with state_path.open("r") as fh:
            data = json.load(fh)
        return cls._from_dict(run_dir, data)

    @classmethod
    def load_or_create(cls, run_dir: Path, run_name: str) -> "RunState":
        """Load existing state or create a fresh one if not present.

        Args:
            run_dir: Directory that contains (or will contain) ``run_state.json``.
            run_name: Run identifier used when creating a fresh state.

        Returns:
            Existing or newly-created RunState instance (not yet saved to disk
            when newly created).
        """
        try:
            return cls.load(run_dir)
        except FileNotFoundError:
            return cls(run_dir, run_name)
