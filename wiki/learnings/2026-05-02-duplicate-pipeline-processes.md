---
title: Duplicate pipeline processes from repeated restarts
type: learning
source_files: run_exploration.py
last_updated: 2026-05-02
---

# Duplicate pipeline processes from repeated restarts

## What happened

Two simultaneous `run_exploration.py` orchestrator instances were spawned during the qknorm OOM debugging cycle. Each spawned its own `train.py` subprocess for stage1_qknorm, both writing to the same `runs/stage1_qknorm/` directory (run_state.json, train_log.csv, checkpoints). The competing GPU allocations caused machine instability.

The error occurred because: (1) the orchestrator process was never explicitly killed before restarting, and (2) the pre-restart process check used `Get-Process python` which missed the processes (they were running under a different session), while `Get-WmiObject Win32_Process` correctly found them.

## Fix

Before any pipeline restart, always use `Get-WmiObject Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, CommandLine` to enumerate ALL python processes regardless of session. `Get-Process python` is unreliable for cross-session detection on this machine.

Kill all existing processes (all PIDs), verify zero processes remain, then spawn exactly one new instance.
