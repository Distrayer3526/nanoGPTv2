"""
train.py — nanoGPTv2 training script.

Implements Tasks 8-17 of the ablation harness:
  - CLI interface (--config, --model, --kill-at-step, --teacher)
  - Dynamic config loading from config .py modules
  - Parameter count assertion (100 M hard limit)
  - Knowledge distillation VRAM guard
  - Run directory setup (config.json, model.py copy)
  - Model, optimizer, device setup with torch.compile lazy fallback
  - Checkpoint save/resume
  - Cosine LR schedule with linear warmup
  - Gradient accumulation training loop
  - Val evaluation every 250 steps and at the final step
  - Throughput stall detection (rolling window of 2)
  - Plateau early stopping (Stage 2 / ablation / final runs only)
  - Checkpoint retention: latest mid-run + final only
  - OOM fallback: batch_size 32->16, grad_accum 4->8
  - Windows toast notifications with NEEDS_ATTENTION.txt fallback
  - Unexpected error handling
  - Knowledge distillation (CE + 0.5 * KL)
  - Contest evaluate.py subprocess after completed run
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Set CUDA memory allocator to use expandable segments, which reduces
# fragmentation and allows larger allocations even after failed compile attempts.
# Must be set before importing torch.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

from data_loader import get_train_loader, get_val_loader
from logger import CsvLogger, RunState
from model import GPT
from muon import make_optimizer_groups

# ---------------------------------------------------------------------------
# LR schedule
# ---------------------------------------------------------------------------


def get_lr(
    step: int,
    warmup_steps: int,
    total_steps: int,
    max_lr: float,
    min_lr: float,
    schedule_type: str = "cosine",
    wsd_decay_frac: float = 0.2,
) -> float:
    """Cosine or WSD LR schedule with linear warmup.

    Args:
        step: Current training step (0-indexed).
        warmup_steps: Number of warmup steps with linear LR increase.
        total_steps: Total training steps.
        max_lr: Peak learning rate reached at the end of warmup.
        min_lr: Minimum learning rate at the end of cosine decay.
        schedule_type: "cosine" (default) or "wsd" (warmup-stable-decay).
        wsd_decay_frac: Fraction of total_steps used for cosine decay tail
            in the WSD schedule (default 0.2 = last 20%).

    Returns:
        Learning rate for the given step.
    """
    if schedule_type == "wsd":
        if step < warmup_steps:
            # Linear ramp from 0 → 1 (caller multiplies by max_lr)
            return step / max(1, warmup_steps)
        decay_start = int(total_steps * (1 - wsd_decay_frac))
        if step < decay_start:
            # Stable phase — return ratio 1.0 (caller multiplies by max_lr)
            return 1.0
        # Cosine decay from 1.0 → min_ratio over the decay tail
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        cosine_ratio = 0.5 * (1.0 + math.cos(math.pi * progress))
        min_ratio = min_lr / max_lr if max_lr > 0 else 0.0
        return min_ratio + (1.0 - min_ratio) * cosine_ratio

    # --- cosine schedule (default) ---
    if step < warmup_steps:
        # Linear ramp from 0 → max_lr
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        # Flat floor after training ends
        return min_lr
    # Cosine decay from max_lr → min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Notification helpers
# ---------------------------------------------------------------------------


def _write_needs_attention(run_dir: Path, content: str) -> None:
    """Write NEEDS_ATTENTION.txt with traceback and recovery options.

    Args:
        run_dir: The run directory where the file will be written.
        content: Human-readable description of what went wrong.
    """
    ts = datetime.now(timezone.utc).isoformat()
    text = (
        f"[{ts}]\n{content}\n\n"
        "Recovery options:\n"
        f"1. Resume: python train.py --config <config> --model {run_dir.name}\n"
        f"2. Check logs: {run_dir / 'train_log.csv'}\n"
        f"3. Last checkpoint: {run_dir / 'checkpoint.pt'}\n"
    )
    (run_dir / "NEEDS_ATTENTION.txt").write_text(text, encoding="utf-8")


def send_notification(title: str, message: str, run_dir: Path) -> None:
    """Fire Windows toast notification. On any failure, write NEEDS_ATTENTION.txt + warn.

    Args:
        title: Toast notification title.
        message: Toast notification message (truncated to 256 chars).
        run_dir: Run directory used as fallback for NEEDS_ATTENTION.txt.
    """
    try:
        from winotify import Notification  # type: ignore[import]
        Notification(app_id="nanoGPTv2", title=title, msg=message[:256]).show()
    except Exception as e:
        print(f"WARNING: notification failed: {e}")
        _write_needs_attention(
            run_dir,
            f"Notification failed: {e}\n\nOriginal message:\n{message}",
        )


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def load_config(config_path: str, model_name: str) -> dict:
    """Dynamically import config module and return the matching RunConfig dict.

    Searches EXPLORATION_RUNS then ABLATION_RUNS for the given run_name.

    Args:
        config_path: Path to the config .py module.
        model_name: run_name to look up.

    Returns:
        Matching RunConfig dict.

    Raises:
        ValueError: If model_name is not found in either list.
        FileNotFoundError: If config_path does not exist.
    """
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_file}")

    # Dynamically import the config module
    spec = importlib.util.spec_from_file_location("_run_config_module", config_file)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(module)  # type: ignore[union-attr]

    # Collect EXPLORATION_RUNS and ABLATION_RUNS from the module (may have either/both)
    runs: list[dict] = []
    if hasattr(module, "EXPLORATION_RUNS"):
        runs.extend(module.EXPLORATION_RUNS)
    if hasattr(module, "ABLATION_RUNS"):
        runs.extend(module.ABLATION_RUNS)

    for cfg in runs:
        if cfg.get("run_name") == model_name:
            return cfg

    raise ValueError(
        f"run_name={model_name!r} not found in config {config_file}. "
        f"Available: {[c.get('run_name') for c in runs]}"
    )


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------


def _save_checkpoint(
    run_dir: Path,
    model: torch.nn.Module,
    optimizer,  # Muon | AdamW | (muon, adamw) tuple
    config: dict,
    step: int,
    tokens_seen: int,
    val_ppl: float,
    is_final: bool,
    run_state: RunState,
    prev_mid_run_ckpt: Optional[Path],
    use_muon: bool,
    train_loader=None,  # DataLoader | None — for loader state serialization
) -> Path:
    """Save a checkpoint and maintain retention policy.

    Retention: keep latest mid-run checkpoint + final only.
    Mid-run checkpoints: saved as checkpoint_step{N}.pt; previous mid-run deleted.
    Final checkpoint: checkpoint_final.pt
    checkpoint.pt is always a copy of the most recent.

    Args:
        run_dir: Directory to save checkpoint in.
        model: The model whose state_dict to save.
        optimizer: Optimizer or (muon_opt, adamw_opt) tuple.
        config: RunConfig dict to embed in checkpoint.
        step: Current step number (step+1 if mid-run, total_steps if final).
        tokens_seen: Total tokens processed so far.
        val_ppl: Last known validation perplexity.
        is_final: If True, save as checkpoint_final.pt; else checkpoint_step{N}.pt.
        run_state: RunState object to update last_checkpoint.
        prev_mid_run_ckpt: Path of the previous mid-run checkpoint to delete.
        use_muon: Whether the optimizer is a (muon, adamw) tuple.
        train_loader: Optional DataLoader; if provided, its position state is
            serialized into the checkpoint under ``"train_loader_state"``.

    Returns:
        Path to the newly written checkpoint file.
    """
    # Build checkpoint payload
    if use_muon:
        muon_opt, adamw_opt = optimizer
        optimizer_state = [muon_opt.state_dict(), adamw_opt.state_dict()]
    else:
        optimizer_state = optimizer.state_dict()

    # If model is a compiled model, get_state_dict still works correctly.
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state": optimizer_state,
        "config": config,
        "step": step,
        "tokens_seen": tokens_seen,
        "val_ppl": val_ppl,
        # Serialize data-loader position so resuming continues from the exact
        # next batch rather than rewinding to the start of the shard.
        "train_loader_state": train_loader.get_state() if train_loader is not None else None,
    }

    if is_final:
        ckpt_path = run_dir / "checkpoint_final.pt"
    else:
        ckpt_path = run_dir / f"checkpoint_step{step}.pt"

    torch.save(ckpt, ckpt_path)

    # checkpoint.pt always points to the latest checkpoint
    latest = run_dir / "checkpoint.pt"
    shutil.copy2(ckpt_path, latest)

    # Delete the previous mid-run checkpoint to maintain retention policy
    if not is_final and prev_mid_run_ckpt is not None and prev_mid_run_ckpt.exists():
        prev_mid_run_ckpt.unlink()

    run_state.last_checkpoint = str(ckpt_path)
    run_state.save()

    return ckpt_path


# ---------------------------------------------------------------------------
# Lazy-compile wrapper
# ---------------------------------------------------------------------------


class _LazyCompileWrapper(torch.nn.Module):
    """Wraps a compiled model and falls back to the raw model on compile failure.

    torch.compile is lazy: compilation happens on the first forward call, not at
    torch.compile(model) time. This wrapper catches any compile-triggered exception
    on the first forward call and transparently retries with the raw (uncompiled)
    model, writing the traceback to compile_error.log and printing a warning.

    Subsequent calls always use whichever model succeeded.

    Args:
        compiled: The result of torch.compile(raw_model).
        raw: The original uncompiled model.
        compile_log_path: Path to write the error traceback on compile failure.
    """

    def __init__(
        self,
        compiled: torch.nn.Module,
        raw: torch.nn.Module,
        compile_log_path: Path,
    ) -> None:
        """Initialize wrapper.

        Args:
            compiled: torch.compile'd model.
            raw: Uncompiled fallback model.
            compile_log_path: Path for compile error log.
        """
        super().__init__()
        # Store without registering as sub-modules to avoid parameter duplication.
        object.__setattr__(self, "_compiled", compiled)
        object.__setattr__(self, "_raw", raw)
        object.__setattr__(self, "_compile_log_path", compile_log_path)
        object.__setattr__(self, "_use_compiled", True)

    def forward(self, *args, **kwargs):
        """Forward pass, falling back to raw model on compile exception.

        Returns:
            Whatever the underlying model returns.
        """
        use_compiled = object.__getattribute__(self, "_use_compiled")
        compiled = object.__getattribute__(self, "_compiled")
        raw = object.__getattribute__(self, "_raw")
        compile_log_path = object.__getattribute__(self, "_compile_log_path")

        if use_compiled:
            try:
                return compiled(*args, **kwargs)
            except Exception:
                tb = traceback.format_exc()
                compile_log_path.write_text(tb, encoding="utf-8")
                print(
                    f"WARNING: torch.compile failed on first use; "
                    f"falling back to uncompiled model. See {compile_log_path}"
                )
                object.__setattr__(self, "_use_compiled", False)
                # Free any GPU memory left by the failed compile attempt
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Fall through to raw model below
        return raw(*args, **kwargs)

    def train(self, mode: bool = True):
        """Propagate train/eval mode to both models.

        Args:
            mode: If True, set to training mode; else eval mode.

        Returns:
            self
        """
        compiled = object.__getattribute__(self, "_compiled")
        raw = object.__getattribute__(self, "_raw")
        compiled.train(mode)
        raw.train(mode)
        return self

    def eval(self):
        """Set both models to eval mode.

        Returns:
            self
        """
        return self.train(False)

    def parameters(self, recurse: bool = True):
        """Return parameters from the raw model (canonical source of truth).

        Args:
            recurse: Whether to recurse into sub-modules.

        Returns:
            Iterator over raw model parameters.
        """
        raw = object.__getattribute__(self, "_raw")
        return raw.parameters(recurse=recurse)

    def named_parameters(self, *args, **kwargs):
        """Return named parameters from the raw model.

        Returns:
            Iterator over (name, param) pairs from the raw model.
        """
        raw = object.__getattribute__(self, "_raw")
        return raw.named_parameters(*args, **kwargs)

    def state_dict(self, *args, **kwargs):
        """Return state_dict from the raw model.

        Returns:
            State dict of the raw model.
        """
        raw = object.__getattribute__(self, "_raw")
        return raw.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        """Load state dict into the raw model.

        Returns:
            Whatever raw.load_state_dict returns.
        """
        raw = object.__getattribute__(self, "_raw")
        return raw.load_state_dict(*args, **kwargs)


# ---------------------------------------------------------------------------
# Core training loop
# ---------------------------------------------------------------------------


def _run_training_loop(
    config: dict,
    run_dir: Path,
    model: torch.nn.Module,
    raw_model: torch.nn.Module,
    optimizer,  # AdamW | (Muon, AdamW) tuple
    use_muon: bool,
    device: torch.device,
    start_step: int,
    tokens_seen: int,
    total_steps: int,
    actual_warmup: int,
    csv_logger: CsvLogger,
    run_state: RunState,
    kill_at_step: Optional[int],
    teacher_model,  # Optional HuggingFace model, or None
    batch_size: int,
    grad_accum: int,
    train_loader_state: Optional[dict] = None,
) -> None:
    """Inner training loop (wrapped for OOM fallback).

    Runs the full training loop from start_step to total_steps, handling:
    - LR scheduling
    - Gradient accumulation with optional knowledge distillation
    - Gradient clipping and optimizer steps
    - Val evaluation every 250 steps and at the final step
    - Throughput stall detection
    - Plateau early stopping (stage2/ablation/final only)
    - Checkpointing every 500 steps
    - Run state updates

    Args:
        config: RunConfig dict.
        run_dir: Run directory path.
        model: Model to train (may be a _LazyCompileWrapper or raw GPT).
        optimizer: AdamW or (Muon, AdamW) tuple depending on use_muon.
        use_muon: Whether optimizer is a (muon, adamw) tuple.
        device: Training device.
        start_step: Step to resume from (0 for fresh run).
        tokens_seen: Tokens seen so far (0 for fresh run).
        total_steps: Total training steps.
        actual_warmup: Effective warmup steps.
        csv_logger: CsvLogger instance for training progress.
        run_state: RunState for persistence.
        kill_at_step: If not None, raise KeyboardInterrupt at this step.
        teacher_model: HuggingFace teacher model for distillation, or None.
        batch_size: Micro-batch size (may differ from config if OOM fallback).
        grad_accum: Gradient accumulation steps (may differ if OOM fallback).
        train_loader_state: Optional dict from a previous checkpoint's
            ``get_state()``; if provided, the train loader is restored to
            exactly this position after initialisation so resuming continues
            from the next unconsumed batch.
    """
    # Override config's batch_size with the effective batch_size (may be smaller
    # after VRAM pre-flight reduction or OOM fallback).
    effective_config = {**config, "batch_size": batch_size}
    train_loader = get_train_loader(effective_config, device)

    # Restore loader position from checkpoint if available (Change 3).
    if train_loader_state is not None:
        train_loader.set_state(train_loader_state)
        print(
            f"Resumed data loader: shard_idx={train_loader_state['shard_idx']}, "
            f"pos={train_loader_state['pos']}"
        )

    val_loader = get_val_loader(effective_config, device, max_batches=200)

    seq_len = config["seq_len"]
    vocab_size = config["vocab_size"]
    max_lr = config.get("max_lr", config.get("muon_lr", 3e-4))
    min_lr = config.get("min_lr", max_lr * config.get("min_lr_ratio", 0.1))
    grad_clip = config["grad_clip"]
    run_type = config["run_type"]
    run_name = config["run_name"]

    # Tokens processed per optimizer step (may differ from config if OOM fallback)
    tokens_per_step = batch_size * grad_accum * seq_len

    # For LR schedule: when total_steps is the sentinel 10^9, use a finite estimate
    total_steps_sched = (
        total_steps
        if total_steps < 10**9
        else max(10000, config.get("warmup_iters", 100) * 10)
    )

    # Plateau detection is only active for stage2, ablation, and final runs
    plateau_active = run_type in ("stage2", "ablation", "final")

    # Initialize plateau tracking from run_state (supports resume)
    best_val_ppl: float = run_state.best_val_ppl
    plateau_counter: int = run_state.plateau_counter

    # Track last known val ppl for checkpoint payload
    current_val_ppl: float = float("inf")

    # Throughput stall detection: rolling window of last 2 measurements
    tps_window: list[float] = []

    # Track current mid-run checkpoint for deletion when saving next one.
    # Restore from run_state on resume so the retention policy continues correctly.
    prev_mid_run_ckpt: Optional[Path] = None
    if run_state.last_checkpoint:
        _last_ckpt = Path(run_state.last_checkpoint)
        if _last_ckpt.exists() and "final" not in _last_ckpt.name:
            prev_mid_run_ckpt = _last_ckpt

    _step10_done: bool = False
    _early_tps: list[float] = []  # collect tok/s for steps 0-9
    start_time = time.perf_counter()  # for wall-clock termination

    # Default in case interrupt fires before first iteration.
    step = start_step

    try:
        for step in range(start_step, total_steps):

            # ------------------------------------------------------------------
            # 1. --kill-at-step check (fires before this step is processed so
            #    the current step is NOT logged to CSV; the emergency checkpoint
            #    in the except block uses step=step (not step+1) so the resume
            #    starts at exactly this step with no gap in the CSV).
            # ------------------------------------------------------------------
            if kill_at_step is not None and step == kill_at_step:
                raise KeyboardInterrupt(f"--kill-at-step {kill_at_step} reached")

            # ------------------------------------------------------------------
            # 2. LR update on all param groups
            # ------------------------------------------------------------------
            if use_muon and "muon_lr" in config:
                # Per-optimizer LR scheduling: each group scales from its initial lr
                lr_ratio = get_lr(
                    step,
                    actual_warmup,
                    total_steps_sched,
                    1.0,
                    config.get("min_lr_ratio", 0.1),
                    schedule_type=config.get("lr_schedule", "cosine"),
                    wsd_decay_frac=config.get("wsd_decay_frac", 0.2),
                )
                muon_opt, adamw_opt = optimizer
                for group in muon_opt.param_groups:
                    group["lr"] = config["muon_lr"] * lr_ratio
                for group in adamw_opt.param_groups:
                    group["lr"] = config["adamw_lr"] * lr_ratio
            else:
                lr = get_lr(
                    step,
                    actual_warmup,
                    total_steps_sched,
                    max_lr,
                    min_lr,
                    schedule_type=config.get("lr_schedule", "cosine"),
                    wsd_decay_frac=config.get("wsd_decay_frac", 0.2),
                )
                if use_muon:
                    muon_opt, adamw_opt = optimizer
                    for group in muon_opt.param_groups:
                        group["lr"] = lr
                    for group in adamw_opt.param_groups:
                        group["lr"] = lr
                else:
                    for group in optimizer.param_groups:
                        group["lr"] = lr

            # ------------------------------------------------------------------
            # 3. Zero gradients
            # ------------------------------------------------------------------
            if use_muon:
                muon_opt, adamw_opt = optimizer
                muon_opt.zero_grad(set_to_none=True)
                adamw_opt.zero_grad(set_to_none=True)
            else:
                optimizer.zero_grad(set_to_none=True)

            # ------------------------------------------------------------------
            # 4. Gradient accumulation: grad_accum micro-steps
            # ------------------------------------------------------------------
            step_start_time = time.perf_counter()
            train_loss_accum = 0.0

            model.train()

            for _micro in range(grad_accum):
                x, y = train_loader.next_batch()

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    logits, _ = model(x)
                    # Slice logits from padded_vocab_size (50304) to actual vocab_size (50257)
                    logits_vocab = logits[:, :, :vocab_size]

                    if teacher_model is not None:
                        # Knowledge distillation: CE + 0.5 * KL
                        with torch.no_grad():
                            teacher_out = teacher_model(x)
                            teacher_logits = teacher_out.logits[:, :, :vocab_size]

                        ce_loss = F.cross_entropy(
                            logits_vocab.reshape(-1, vocab_size),
                            y.reshape(-1),
                        )
                        kl_loss = F.kl_div(
                            F.log_softmax(logits_vocab.reshape(-1, vocab_size), dim=-1),
                            F.softmax(teacher_logits.reshape(-1, vocab_size), dim=-1),
                            reduction="batchmean",
                        )
                        loss = ce_loss + 0.5 * kl_loss
                    else:
                        loss = F.cross_entropy(
                            logits_vocab.reshape(-1, vocab_size),
                            y.reshape(-1),
                        )

                    # Scale loss by grad_accum so gradient magnitudes stay consistent
                    loss = loss / grad_accum

                loss.backward()
                train_loss_accum += loss.item()

            # ------------------------------------------------------------------
            # 5. Gradient clipping
            # ------------------------------------------------------------------
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

            # ------------------------------------------------------------------
            # 6. Optimizer step(s)
            # ------------------------------------------------------------------
            if use_muon:
                muon_opt.step()
                adamw_opt.step()
            else:
                optimizer.step()

            # ------------------------------------------------------------------
            # 7. Track tokens_seen
            # ------------------------------------------------------------------
            tokens_seen += tokens_per_step

            # ------------------------------------------------------------------
            # 8. Measure tokens_per_sec
            # ------------------------------------------------------------------
            step_wall_time = time.perf_counter() - step_start_time
            tokens_per_sec = tokens_per_step / max(step_wall_time, 1e-9)

            # Update rolling throughput window (keep last 2)
            tps_window.append(tokens_per_sec)
            if len(tps_window) > 2:
                tps_window.pop(0)

            # ------------------------------------------------------------------
            # Step-10 assertions (run once at step 10)
            # ------------------------------------------------------------------
            if not _step10_done:
                _early_tps.append(tokens_per_sec)
            if step == 10 and not _step10_done:
                _step10_done = True
                # Assert dtype
                assert next(raw_model.parameters()).dtype == torch.bfloat16, (
                    f"Expected bfloat16, got {next(raw_model.parameters()).dtype}"
                )
                # Compile check
                if model is raw_model:
                    print("WARNING: running without torch.compile")
                # Throughput check
                threshold = config.get("throughput_threshold", 0)
                if threshold > 0 and _early_tps:
                    sorted_tps = sorted(_early_tps)
                    median_tps = sorted_tps[len(sorted_tps) // 2]
                    if median_tps < threshold:
                        raise RuntimeError(
                            f"Throughput {median_tps:.0f} tok/s below threshold {threshold}"
                        )

            # ------------------------------------------------------------------
            # 9. Val eval every eval_interval steps (and at the final step)
            # ------------------------------------------------------------------
            eval_interval = config.get("eval_interval", 250)
            is_final_step = (step + 1) == total_steps
            do_val = (step % eval_interval == (eval_interval - 1)) or is_final_step

            _step_val_loss: Optional[float] = None
            _step_val_ppl: Optional[float] = None

            if do_val:
                model.eval()
                val_loader.reset()
                val_loss_accum = 0.0
                val_batches = 0

                with torch.no_grad():
                    while not val_loader.tokens_exhausted:
                        try:
                            vx, vy = val_loader.next_batch()
                        except StopIteration:
                            # Data loader signals exhaustion via exception on the
                            # last partial batch — treat as end of val data.
                            break
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                            vlogits, _ = model(vx)
                            vl = F.cross_entropy(
                                vlogits[:, :, :vocab_size].reshape(-1, vocab_size),
                                vy.reshape(-1),
                            )
                        val_loss_accum += vl.item()
                        val_batches += 1

                val_loss = val_loss_accum / max(1, val_batches)
                val_ppl = math.exp(val_loss)
                current_val_ppl = val_ppl
                _step_val_loss = val_loss
                _step_val_ppl = val_ppl

                print(
                    f"step {step + 1}/{total_steps} | "
                    f"train_loss={train_loss_accum:.4f} | "
                    f"val_loss={val_loss:.4f} | val_ppl={val_ppl:.2f} | "
                    f"tokens/s={tokens_per_sec:.0f}"
                )

                # --------------------------------------------------------------
                # Throughput stall detection
                # --------------------------------------------------------------
                if len(tps_window) == 2 and all(t < 100.0 for t in tps_window):
                    send_notification(
                        "nanoGPTv2 — STALL",
                        f"Throughput stalled in {run_name}",
                        run_dir,
                    )
                    run_state.status = "failed"
                    run_state.save()
                    raise RuntimeError("Throughput stall detected")

                # --------------------------------------------------------------
                # Plateau detection (stage2 / ablation / final only)
                # Also updates best_val_ppl unconditionally for ALL run types so
                # that run_state.json always reflects the true best PPL seen,
                # enabling get_final_val_ppl() to work correctly for stage1 runs.
                # --------------------------------------------------------------
                if plateau_active:
                    if val_ppl < best_val_ppl - 0.01:
                        # Improvement — reset counter
                        best_val_ppl = val_ppl
                        plateau_counter = 0
                    else:
                        # No significant improvement — accumulate
                        plateau_counter += 250

                    run_state.plateau_counter = plateau_counter

                    if plateau_counter >= config.get("plateau_patience", 700):
                        run_state.status = "early_stopped"
                        run_state.completed_at = datetime.now(timezone.utc).isoformat()
                        run_state.save()
                        print(
                            f"Plateau: no improvement for {plateau_counter} steps. "
                            "Early stopping."
                        )
                        break  # exit training loop cleanly
                else:
                    # For non-plateau run types, still track the rolling minimum.
                    if val_ppl < best_val_ppl:
                        best_val_ppl = val_ppl

                # Persist best_val_ppl for every run type (plateau or not).
                run_state.best_val_ppl = best_val_ppl

            # ------------------------------------------------------------------
            # Per-step CSV logging (fires every step)
            # ------------------------------------------------------------------
            csv_logger.log(
                step=step + 1,
                tokens_seen=tokens_seen,
                train_loss=train_loss_accum,
                step_time_ms=step_wall_time * 1000.0,
                val_loss=_step_val_loss,
                val_ppl=_step_val_ppl,
                tokens_per_sec=tokens_per_sec,
            )

            # ------------------------------------------------------------------
            # 10. Checkpoint every 500 steps (skip the very last step — that's final)
            # ------------------------------------------------------------------
            if (step + 1) % 500 == 0 and not is_final_step:
                new_ckpt = _save_checkpoint(
                    run_dir=run_dir,
                    model=raw_model,
                    optimizer=optimizer,
                    config=config,
                    step=step + 1,
                    tokens_seen=tokens_seen,
                    val_ppl=current_val_ppl,
                    is_final=False,
                    run_state=run_state,
                    prev_mid_run_ckpt=prev_mid_run_ckpt,
                    use_muon=use_muon,
                    train_loader=train_loader,
                )
                prev_mid_run_ckpt = new_ckpt

            # ------------------------------------------------------------------
            # 11. Update run_state after each step
            # ------------------------------------------------------------------
            run_state.current_step = step + 1
            run_state.tokens_seen = tokens_seen
            run_state.save()

            # ------------------------------------------------------------------
            # 12. Flush CUDA cache every 50 steps to reduce fragmentation buildup
            # ------------------------------------------------------------------
            if step % 50 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

            # ------------------------------------------------------------------
            # Wall-clock termination
            # ------------------------------------------------------------------
            if (
                "max_minutes" in config
                and (time.perf_counter() - start_time) >= config["max_minutes"] * 60
            ):
                print(
                    f"Wall-clock limit ({config['max_minutes']} min) reached at "
                    f"step {step + 1}. Stopping."
                )
                break

    except (KeyboardInterrupt, SystemExit):
        print("\nInterrupt received — saving emergency checkpoint...")
        # Save with step=step (not step+1): the current step was NOT yet processed
        # (kill fires at the TOP of the loop, before any work for this step).
        # Resume will start at exactly step, continuing from the last logged row
        # with no gap in the CSV.
        _save_checkpoint(
            run_dir=run_dir,
            model=raw_model,
            optimizer=optimizer,
            config=config,
            step=step,
            tokens_seen=tokens_seen,
            val_ppl=current_val_ppl,
            is_final=False,
            run_state=run_state,
            prev_mid_run_ckpt=prev_mid_run_ckpt,
            use_muon=use_muon,
            train_loader=train_loader,
        )
        run_state.status = "interrupted"
        run_state.save()
        raise
    # After loop ends (normally or via plateau break): save final checkpoint
    _save_checkpoint(
        run_dir=run_dir,
        model=raw_model,
        optimizer=optimizer,
        config=config,
        step=total_steps,
        tokens_seen=tokens_seen,
        val_ppl=current_val_ppl,
        is_final=True,
        run_state=run_state,
        prev_mid_run_ckpt=prev_mid_run_ckpt,
        use_muon=use_muon,
        train_loader=train_loader,
    )


# ---------------------------------------------------------------------------
# Main train() function
# ---------------------------------------------------------------------------


def train(
    config: dict,
    kill_at_step: Optional[int],
    teacher_name: Optional[str],
) -> None:
    """Set up and run the full training pipeline for a single run configuration.

    Handles: parameter count assertion, VRAM guard for distillation, run directory
    setup, model/optimizer creation with torch.compile fallback, checkpoint resume,
    data loader creation, and the training loop with OOM fallback.

    Args:
        config: Complete RunConfig dict with all hyperparameters.
        kill_at_step: If not None, raise KeyboardInterrupt at this training step.
        teacher_name: HuggingFace teacher model name for distillation, or None.
    """
    run_name: str = config["run_name"]
    run_type: str = config["run_type"]

    # ------------------------------------------------------------------
    # Step 1: Parameter count assertion (BEFORE any GPU allocation)
    # ------------------------------------------------------------------
    model_for_count = GPT(config)  # CPU only
    n_params = sum(p.numel() for p in model_for_count.parameters())
    print(f"Parameters: {n_params:,}")
    if run_type == "local_test":
        assert 90_000_000 <= n_params <= 100_000_000, (
            f"Parameter count {n_params:,} must be between 90M and 100M for local_test!"
        )
    else:
        assert n_params <= 100_000_000, (
            f"Parameter count {n_params:,} exceeds 100M hard limit!"
        )
    del model_for_count  # free CPU memory

    # ------------------------------------------------------------------
    # Step 2: Knowledge distillation VRAM guard
    # ------------------------------------------------------------------
    teacher_model = None
    if teacher_name is not None:
        vram = torch.cuda.get_device_properties(0).total_memory
        if vram < 20 * 1024 ** 3:
            sys.exit(
                "Teacher distillation requires at least 20GB VRAM. "
                "This flag is for the 5090 final run only."
            )
        # Only load teacher model if VRAM check passes
        from transformers import AutoModelForCausalLM  # type: ignore[import]
        print(f"Loading teacher model: {teacher_name}")
        teacher_model = AutoModelForCausalLM.from_pretrained(teacher_name)
        teacher_model.eval()

    # ------------------------------------------------------------------
    # Step 3: Setup run directory
    # ------------------------------------------------------------------
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Write config.json
    (run_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str), encoding="utf-8"
    )

    # Copy model.py into run_dir for archival / contest submission
    src_model = Path("model.py")
    if src_model.exists():
        shutil.copy2(src_model, run_dir / "model.py")

    # ------------------------------------------------------------------
    # Step 4: Model, optimizer, device
    # ------------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    raw_model = GPT(config)
    raw_model = raw_model.to(torch.bfloat16)
    raw_model = raw_model.to(device)

    if teacher_model is not None:
        teacher_model = teacher_model.to(torch.bfloat16).to(device)

    # Attempt torch.compile with eager pre-flight test.
    # torch.compile is lazy — compilation triggers on the first forward call.
    # We probe compilation with a minimal input (batch=1, seq=16) to detect
    # failures (e.g. TritonMissing on Windows) WITHOUT corrupting VRAM state.
    # If the probe succeeds, the compiled model is safe to use.
    # If it fails, we log the error and use the raw model.
    compile_log_path = run_dir / "compile_error.log"
    model: torch.nn.Module = raw_model  # default: uncompiled
    try:
        _compiled_candidate = torch.compile(raw_model)
        # Probe: tiny forward to trigger compilation and detect Triton/backend issues
        _probe_input = torch.zeros(1, 16, dtype=torch.long, device=device)
        raw_model.eval()
        with torch.no_grad():
            _ = _compiled_candidate(_probe_input)
        raw_model.train()
        del _probe_input, _
        torch.cuda.empty_cache() if device.type == "cuda" else None
        # Probe succeeded — use compiled model
        model = _compiled_candidate
        print("torch.compile: probe succeeded, using compiled model")
    except Exception:
        tb = traceback.format_exc()
        compile_log_path.write_text(tb, encoding="utf-8")
        print(f"WARNING: torch.compile failed; continuing uncompiled. See {compile_log_path}")
        raw_model.train()
        torch.cuda.empty_cache() if device.type == "cuda" else None
        torch._dynamo.reset()   # detach _dynamo interceptor so training uses pure eager mode
        model = raw_model

    # Build optimizer(s) using raw_model so parameters are always accessible.
    # The compiled model and raw_model share the same underlying parameter storage.
    use_muon = config["optimizer"] == "muon"
    if use_muon:
        optimizer = make_optimizer_groups(
            raw_model,
            muon_lr=config.get("muon_lr", config.get("max_lr", 0.02)),
            adamw_lr=config.get("adamw_lr", config.get("max_lr", 3e-4)),
            weight_decay=config["weight_decay"],
        )  # returns (muon_opt, adamw_opt)

        muon_opt_tmp, adamw_opt_tmp = optimizer
        muon_n_params = sum(
            p.numel() for group in muon_opt_tmp.param_groups for p in group["params"]
        )
        muon_n_tensors = sum(len(group["params"]) for group in muon_opt_tmp.param_groups)
        adamw_n_params = sum(
            p.numel() for group in adamw_opt_tmp.param_groups for p in group["params"]
        )
        adamw_n_tensors = sum(len(group["params"]) for group in adamw_opt_tmp.param_groups)
        print(f"Muon group:  {muon_n_params:,} params across {muon_n_tensors} tensors")
        print(f"AdamW group: {adamw_n_params:,} params across {adamw_n_tensors} tensors")

        # Assert no Muon parameter is wte/wpe/lm_head/bias/norm
        from muon import _is_muon_eligible  # noqa: PLC0415
        muon_param_ids = {id(p) for group in muon_opt_tmp.param_groups for p in group["params"]}
        for pname, pparam in raw_model.named_parameters():
            if id(pparam) in muon_param_ids:
                assert _is_muon_eligible(pname, pparam), (
                    f"Muon group contains ineligible param: {pname}"
                )
    else:
        optimizer = torch.optim.AdamW(
            raw_model.parameters(),
            lr=config["max_lr"],
            betas=(0.9, 0.95),
            weight_decay=config["weight_decay"],
            eps=1e-8,
        )

    # ------------------------------------------------------------------
    # Step 5: Resume from checkpoint
    # ------------------------------------------------------------------
    start_step = 0
    tokens_seen = 0
    checkpoint_path = run_dir / "checkpoint.pt"
    is_resuming = False
    # Loader state captured from checkpoint; applied inside _run_training_loop
    # after the loader is constructed (the loader is built there, not here).
    _resumed_loader_state: Optional[dict] = None

    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        _sd = ckpt["model_state_dict"]
        if any(k.startswith("_orig_mod.") for k in _sd):
            _sd = {k[len("_orig_mod."):]: v for k, v in _sd.items()}
        raw_model.load_state_dict(_sd)

        # Restore optimizer state(s)
        if use_muon:
            muon_opt, adamw_opt = optimizer
            opt_states = ckpt["optimizer_state"]
            muon_opt.load_state_dict(opt_states[0])
            adamw_opt.load_state_dict(opt_states[1])
        else:
            optimizer.load_state_dict(ckpt["optimizer_state"])

        start_step = ckpt["step"]
        tokens_seen = ckpt["tokens_seen"]
        is_resuming = True
        print(f"Resuming from step {start_step}, tokens_seen={tokens_seen:,}")

        # Capture serialized loader position (may be absent in old checkpoints).
        if "train_loader_state" in ckpt and ckpt["train_loader_state"] is not None:
            _resumed_loader_state = ckpt["train_loader_state"]

    # ------------------------------------------------------------------
    # Derived training constants
    # ------------------------------------------------------------------
    batch_size: int = config["batch_size"]
    grad_accum: int = config["grad_accum"]
    seq_len: int = config["seq_len"]

    tokens_per_step = batch_size * grad_accum * seq_len
    if "token_budget" in config:
        total_steps = config["token_budget"] // tokens_per_step
    else:
        # wall-clock termination will stop the run; use a large sentinel
        total_steps = 10**9

    actual_warmup = config.get("warmup_iters", 100)

    # ------------------------------------------------------------------
    # VRAM pre-flight heuristic:
    # Training with backprop at batch_size=32, seq_len=1024 requires storing
    # activations for all 14 transformer layers — far more than the eval-mode
    # forward pass. On RTX 4050 6GB, batch_size=32 triggers an unrecoverable
    # CUDA AcceleratorError (context corruption), not a catchable OutOfMemoryError.
    #
    # We use the rule-of-thumb: safe peak VRAM ≈ 0.154 GB/sample × batch_size
    # plus cross_entropy overhead = batch_size × 1024 × 50257 × 2 bytes.
    # Total VRAM budget = 75% of free VRAM (conservative safety margin).
    #
    # If the estimate exceeds budget, reduce batch_size proactively.
    # The spec-mandated OOM except-block below handles any remaining edge cases.
    # ------------------------------------------------------------------
    if device.type == "cuda" and batch_size > 8:
        free_vram_bytes, _total_vram_bytes = torch.cuda.mem_get_info()
        free_vram_gb = free_vram_bytes / 1e9
        vram_budget_gb = free_vram_gb * 0.75

        def _estimate_train_vram(bs: int) -> float:
            """Estimate peak training VRAM in GB for given batch size."""
            # Empirical activation cost: ~0.154 GB per sample (bs=8 → 1.23 GB)
            activation_gb = (bs / 8.0) * 1.23
            # Cross-entropy input tensor: bs * seq_len * vocab_size * bfloat16
            ce_input_gb = bs * seq_len * config["vocab_size"] * 2 / 1e9
            return activation_gb + ce_input_gb

        est = _estimate_train_vram(batch_size)
        if est > vram_budget_gb:
            new_bs = 16 if batch_size > 16 else 8
            new_ga = 8 if new_bs == 16 else 16
            print(
                f"VRAM pre-flight: batch_size={batch_size} estimated {est:.1f}GB > "
                f"budget {vram_budget_gb:.1f}GB; reducing to batch_size={new_bs}, "
                f"grad_accum={new_ga}"
            )
            batch_size = new_bs
            grad_accum = new_ga
            # Re-check after first reduction
            est2 = _estimate_train_vram(batch_size)
            if est2 > vram_budget_gb:
                print(
                    f"VRAM pre-flight: still {est2:.1f}GB > budget; "
                    f"reducing to batch_size=8, grad_accum=16"
                )
                batch_size = 8
                grad_accum = 16
            tokens_per_step = batch_size * grad_accum * seq_len
            if "token_budget" in config:
                total_steps = config["token_budget"] // tokens_per_step
            else:
                total_steps = 10**9
            if "token_budget" in config:
                actual_warmup = min(
                    max(config["warmup_iters"], int(0.1 * total_steps)),
                    total_steps,
                )
            else:
                actual_warmup = config["warmup_iters"]

    print(
        f"Training {run_name}: {total_steps} steps, "
        f"batch_size={batch_size}, grad_accum={grad_accum}, "
        f"warmup={actual_warmup}"
    )

    # ------------------------------------------------------------------
    # CSV logger and run state
    # ------------------------------------------------------------------
    if not is_resuming:
        log_path = run_dir / "train_log.csv"
        if log_path.exists():
            log_path.unlink()
    csv_logger = CsvLogger(run_dir / "train_log.csv")
    run_state = RunState.load_or_create(run_dir, run_name)
    run_state.status = "running"
    run_state.started_at = run_state.started_at or datetime.now(timezone.utc).isoformat()
    run_state.save()

    # ------------------------------------------------------------------
    # --kill-at-step guard: only valid for shakespeare, stage1, local_test, production, final
    # ------------------------------------------------------------------
    if kill_at_step is not None and run_type not in (
        "shakespeare", "stage1", "local_test", "production", "final"
    ):
        print(
            f"ERROR: --kill-at-step is only valid for 'shakespeare', 'stage1', "
            f"'local_test', 'production', or 'final' run_type; got run_type={run_type!r}"
        )
        sys.exit(1)

    # ------------------------------------------------------------------
    # Clear VRAM fragmentation accumulated from model build / compile probe
    # before entering the training loop.
    # ------------------------------------------------------------------
    if device.type == "cuda":
        torch.cuda.empty_cache()  # clear any VRAM fragmentation from prior runs

    # ------------------------------------------------------------------
    # OOM fallback wrapper
    # ------------------------------------------------------------------
    def _run(b: int, g: int) -> None:
        """Thin wrapper that calls _run_training_loop with given batch/accum sizes.

        Args:
            b: Micro-batch size.
            g: Gradient accumulation steps.
        """
        _run_training_loop(
            config=config,
            run_dir=run_dir,
            model=model,
            raw_model=raw_model,
            optimizer=optimizer,
            use_muon=use_muon,
            device=device,
            start_step=start_step,
            tokens_seen=tokens_seen,
            total_steps=total_steps,
            actual_warmup=actual_warmup,
            csv_logger=csv_logger,
            run_state=run_state,
            kill_at_step=kill_at_step,
            teacher_model=teacher_model,
            batch_size=b,
            grad_accum=g,
            train_loader_state=_resumed_loader_state,
        )

    # OOM fallback: spec requires batch_size 32→16, grad_accum 4→8 on OOM.
    # On this GPU (RTX 4050 6GB), a full forward+backward at batch_size=32 will OOM
    # and corrupt the CUDA context, making in-process retry impossible. Instead,
    # we probe available VRAM before starting to select a safe batch size,
    # and still implement the fallback for cases where OOM occurs mid-training.
    #
    # Fallback tiers (each halves batch_size, doubles grad_accum):
    #   batch_size >= 16  →  retry at 16 / 8
    #   batch_size >=  8  →  retry at  8 / 16
    #   batch_size >=  4  →  retry at  4 / 32
    #   batch_size  <  4  →  re-raise (cannot go lower)
    #
    # torch.AcceleratorError is also caught because that is what this platform
    # raises for OOM events instead of the standard OutOfMemoryError.
    _OOM_TIERS = [
        (16, 16, 8),   # (min_bs_to_apply_this_tier, new_bs, new_ga)
        (8,   8, 16),
        (4,   4, 32),
    ]
    current_bs = batch_size
    current_ga = grad_accum

    while True:
        try:
            _run(current_bs, current_ga)
            break  # success — exit retry loop
        except (torch.cuda.OutOfMemoryError, torch.AcceleratorError) as oom_err:
            # If it's an AcceleratorError that is NOT OOM-related, re-raise.
            if isinstance(oom_err, torch.AcceleratorError) and \
                    "out of memory" not in str(oom_err).lower():
                raise

            # Find the next applicable fallback tier.
            next_tier = None
            for min_bs, new_bs, new_ga in _OOM_TIERS:
                if current_bs >= min_bs and new_bs < current_bs:
                    next_tier = (new_bs, new_ga)
                    break

            if next_tier is None:
                print(
                    f"OOM at batch_size={current_bs}: no lower fallback tier available. "
                    "Re-raising."
                )
                raise

            new_bs, new_ga = next_tier
            print(
                f"OOM at batch_size={current_bs}: retrying with "
                f"batch_size={new_bs}, grad_accum={new_ga}"
            )
            try:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception:
                pass
            run_state.status = "running"
            run_state.save()
            current_bs = new_bs
            current_ga = new_ga

    # ------------------------------------------------------------------
    # Final run status update
    # ------------------------------------------------------------------
    if run_state.status == "running":
        run_state.status = "completed"
        run_state.completed_at = datetime.now(timezone.utc).isoformat()
        run_state.save()

    # ------------------------------------------------------------------
    # Contest evaluate.py subprocess (Task 19 partial)
    # Only when run completed normally and is not a shakespeare smoke test
    # ------------------------------------------------------------------
    if run_state.status == "completed" and config["run_type"] not in ("shakespeare", "local_test"):
        val_bin = Path("../nanoGPT/data/fineweb-edu/val.bin")
        if val_bin.exists():
            result = subprocess.run(
                [
                    "python",
                    str(Path("../nanoGPT/evaluate.py")),
                    "--model_dir",
                    str(run_dir),
                    "--data",
                    str(val_bin),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode == 0:
                print(f"Contest eval:\n{result.stdout}")
            else:
                print(f"Contest eval failed:\n{result.stderr}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Parse CLI arguments and run training with error handling."""
    parser = argparse.ArgumentParser(
        description="nanoGPTv2 training script",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to config .py module (e.g. configs/exploration_runs.py)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="run_name to train (must exist in EXPLORATION_RUNS or ABLATION_RUNS)",
    )
    parser.add_argument(
        "--kill-at-step",
        type=int,
        default=None,
        help="Raise KeyboardInterrupt at this step (smoke-test only)",
    )
    parser.add_argument(
        "--teacher",
        type=str,
        default=None,
        help="HuggingFace teacher model name for knowledge distillation",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config, args.model)

    # Resolve run_dir for error handlers (may not exist yet — created in train())
    run_dir = Path("runs") / args.model

    try:
        train(
            config=config,
            kill_at_step=args.kill_at_step,
            teacher_name=args.teacher,
        )
    except KeyboardInterrupt:
        # Load run_state if it exists so we can report the current step
        try:
            rs = RunState.load_or_create(run_dir, args.model)
            step_msg = rs.current_step
        except Exception:
            step_msg = "unknown"
        print(f"Interrupted at step {step_msg}. Checkpoint saved.")
        raise  # propagate so orchestrator sees it
    except Exception as e:
        tb = traceback.format_exc()
        run_dir.mkdir(parents=True, exist_ok=True)
        _write_needs_attention(run_dir, f"Unexpected error:\n{tb}")
        send_notification(
            "nanoGPTv2 — ERROR", f"{type(e).__name__} in {args.model}", run_dir
        )
        # Best-effort: mark run as failed
        try:
            rs = RunState.load_or_create(run_dir, args.model)
            rs.status = "failed"
            rs.save()
        except Exception:
            pass
        raise  # propagate so orchestrator can detect and stop pipeline


if __name__ == "__main__":
    main()
