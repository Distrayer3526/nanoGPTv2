# CLAUDE.md — nanoGPTv2 Ablation Harness

## Role

You are the lead developer for this project. Your goal is to implement a fully autonomous nanoGPT ablation harness as specified in `SPEC.md`.

For any task involving writing, modifying, or debugging files:
- Spawn a subagent with a scoped prompt (exact files, task, verification command)
- Wait for the subagent to report back before proceeding
- Do not implement the task yourself

For single tool calls (reading a file, checking git status, running a command): act directly.
Never read large portions of the codebase yourself — delegate exploration to a subagent and receive its summary.

## Subagent Monitoring

Before spawning any subagent, estimate how long the task will take.

If estimated over 30 minutes:
- Check in every 10–15 minutes to verify the subagent is still producing output and making commits
- Signs of silent failure: no new output for 10+ minutes, no new commits, process appears hung
- On silent failure: spawn a fixer subagent with the original task, what git log shows completed, and what remains — resume from last successful commit, not from scratch

If estimated over 1 hour:
- Design the subagent prompt with explicit commit checkpoints after each logical stage
- On failure: fixer subagent reads git log, finds last checkpoint commit, resumes from there only
- Never re-run work that is already committed and verified

## Context Discipline

- Use wiki pages as the source of truth for understanding the codebase
- Never read raw source files for documented modules
- If something is not in the wiki, spawn a subagent to explore and summarize
- Run /checkpoint before every /compact

## Tech Stack

- Python 3.14.4
- PyTorch 2.11.0+cu130
- Single GPU: RTX 4050, 6 GB VRAM (bfloat16, compute capability 8.9)
- tiktoken (GPT-2 BPE tokenizer)
- matplotlib (plotting)
- conda env: cse251b
- Reference: ../nanoGPT (read-only)

## Commands

```
smoke test:     python smoke_test.py
local test:     python train.py --config configs/local_test.py --model local_test
kill test:      python train.py --config configs/local_test.py --model local_test --kill-at-step 12
lint:           ruff check .
single run:     python train.py --config configs/<file>.py --model <name>
```

## Folder Structure

```
configs/          # RunConfig definitions only — all hyperparameters live here
runs/             # one subdirectory per run: config.json, checkpoint.pt, train_log.csv, run_state.json
runs/_archive/    # prior stage1/stage2 ablation runs (read-only reference)
submission/       # HuggingFace-ready: checkpoint.pt, model.py, config.json, milestone_report.tex, figures/
wiki/             # project knowledge base
```

## Conventions

- `snake_case` for functions and variables; `PascalCase` for classes
- Type hints required on all function signatures
- Docstrings required on all function signatures
- Well-commented code throughout
- `pathlib.Path` everywhere — no hardcoded absolute paths
- CSV logger for all training progress; bare `print()` only for startup messages and notifications
- `padded_vocab_size = 50304` used internally; logits sliced to `50257` in `load_model()` only
- CSV columns (8 total): step, tokens_seen, train_loss, step_time_ms, val_loss, val_ppl, tokens_per_sec, timestamp
- Checkpoint retention: latest mid-run + final only; earlier mid-run checkpoints deleted on new save
- `torch.compile`: attempt with eager pre-flight probe; graceful fallback; log exception to `runs/<name>/compile_error.log`; single warning line; no notification
- OOM fallback: VRAM pre-flight heuristic first; in-loop tiers: `batch_size 32→16→8→4`, `grad_accum 4→8→16→32`; logged to run state
- Plateau detection: val_ppl must improve by > 0.01 vs best seen; evaluated every `eval_interval` steps (default 250); triggers after 700 consecutive non-improving steps — Stage 2 and ablation runs only
- `eval_interval` from config (default 250); local_test uses 150
- `muon_lr` and `adamw_lr` independently scheduled via cosine from their respective initial values (shared lr_ratio signal)
- `max_minutes` triggers wall-clock termination; `token_budget` not used in local_test
- Stage 2 combination order: descending PPL improvement magnitude from Stage 1
- Muon: sourced from KellerJordan/modded-nanogpt, rewritten with type hints + docstrings; invariants: (1) only `ndim==2` params, (2) embeddings/lm_head/biases/LayerNorm in AdamW group, (3) no parameter in both groups
- RoPE base frequency = 10,000
- QK-Norm = RMSNorm on Q and K before attention scores; no learnable scale
- SwiGLU hidden dim = 1,368 (nearest multiple of 8 above 8/3 × 512)
- GQA run: `n_layer=16`, `n_kv_head=4`
- Val evaluated via subprocess to contest `evaluate.py` once per completed run

## Never

- No hardcoded absolute paths — `pathlib.Path` everywhere
- No bare `print()` for training progress — CSV logger only (startup messages and notifications exempt)
- Never modify anything inside `../nanoGPT/` — read-only reference
- Configs modified through config files only — no CLI flag overrides to hyperparameters
- Never skip the parameter count assertion before any training run
- **Never exceed 100 M parameters — this limit cannot be modified without explicit notice to the user**
- Never apply Muon to parameters where `param.ndim != 2`
- Never let any parameter appear in both Muon and AdamW groups
- Never run Stage 2 or ablation runs without Shakespeare debug passing first

## Never (additions)

- Never modify model.py without explicit approval from the user

## Wiki Rules

At session START:
- Read `wiki/_index.md`
- Read only `wiki/modules/` pages relevant to today's task
- Do NOT read raw source files for documented modules — use wiki pages

During the session — write immediately when these happen, do not batch:
- Bug fixed → `wiki/learnings/YYYY-MM-DD-<slug>.md` before moving on
- Design decision made → `wiki/decisions/YYYY-MM-DD-<slug>.md` before moving on
- Module created or significantly changed → write or update `wiki/modules/<name>.md` before moving on
- New pages created → update `wiki/_index.md`

Before every /compact — run /checkpoint first. Do not compact until wiki is current.

Every wiki page must have frontmatter:
```
---
title: [Name]
type: [module | concept | learning | decision]
source_files: [path/to/file.py]
last_updated: YYYY-MM-DD
---
```
