---
title: plot.py Unicode characters crash on Windows cp1252
type: learning
source_files: plot.py
last_updated: 2026-04-30
---

## Bug

Em-dashes (—) and arrows (→) in print statements and chart titles caused `UnicodeEncodeError` on Windows when `plot.py` was called as a subprocess from `run_exploration.py` (cp1252 terminal encoding).

## Impact

Every per-run plot call after a completed stage1 run silently failed; plots were not generated.

## Fix

Replaced all 7 non-ASCII characters with ASCII equivalents (— -> --, → -> ->).
