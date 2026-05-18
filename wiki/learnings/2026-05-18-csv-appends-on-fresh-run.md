---
title: CSV appends on fresh run — fixed by deleting before CsvLogger creation
type: learning
source_files: train.py, logger.py
last_updated: 2026-05-18
---

# CSV Repeated Steps on Fresh Run

## Problem
CsvLogger opens in append mode always. When a run is restarted from scratch
(no checkpoint), it appended to the existing train_log.csv, producing
repeated step sequences (1, 2, 3, 4, 5, 1, 2, 3, 4, 5, ...).

## Fix
In train.py, before creating CsvLogger: track is_resuming=True/False from the
checkpoint load block. If not resuming, delete the existing train_log.csv so
the new run starts with a clean file.

## Location
train.py, before the `csv_logger = CsvLogger(...)` line.
