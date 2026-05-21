# Project Wiki Index

## Modules
- [logger](modules/logger.md) — CsvLogger (7-column CSV: step/tokens_seen/train_loss/step_time_ms/tokens_per_sec/val_loss/val_ppl, optional val fields) + RunState (run_state.json)
- [data_loader](modules/data_loader.md) — Shakespeare download/tokenise, FineWeb-edu shards, DataLoader, factory helpers
- [model](modules/model.md) — GPT architecture: RMSNorm, RotaryEmbedding, CausalSelfAttention (MHA/GQA/QK-Norm/RoPE), MLP (gelu/relu2/swiglu), Block, GPT (tie_embeddings, _init_weights residual-proj scaling), _EvalWrapper, _ContestWrapper, load_model()
- [muon](modules/muon.md) — Muon optimizer (Newton-Schulz orthogonalization), _is_muon_eligible(), make_optimizer_groups()
- [train](modules/train.md) — Single-run training pipeline: CLI, param assert (two-sided for local_test), VRAM preflight, compile fallback, per-optimizer cosine LR, per-step CSV logging, step-10 assertions, eval_interval, wall-clock termination, grad accum, plateau detection, checkpoint retention, OOM fallback, evaluate.py subprocess
- [smoke_test](modules/smoke_test.md) — 20-step loss-descent sanity check: GPT + Muon+AdamW on CPU/GPU, asserts final_loss < initial_loss
- [plot](modules/plot.md) — load_log(), plot_loss_curve(), plot_ppl_curve(), plot_comparison(); outputs to outputs/
- [run_ablations](modules/run_ablations.md) — System-2 ablation pipeline orchestrator: 4 sequential runs, per-run plots, PPL comparison chart
- [run_exploration](modules/run_exploration.md) — System-1 exploration pipeline orchestrator (Tasks 20-21)
- [prepare_submission](modules/prepare_submission.md) — select best ablation run, copy artifacts to submission/
- [configs](modules/configs.md) — production_v2 (8x768, 95.3M, killed at ~40 PPL) and production_v3 (23x512, 98.2M, running, ~38.5 PPL)

## Concepts
(empty)

## Recent Decisions
- [Include QK-Norm in final model](decisions/2026-05-01-qknorm-include-in-final.md) — QK-Norm doesn't improve PPL standalone but is a stability technique worth stacking; include use_qk_norm=True in final ablation
- [Production v2->v3 pivot](decisions/2026-05-20-production-v2-to-v3-pivot.md) — depth increase from 8->23 layers; v3 broke 40 PPL floor but plateauing at 38.5
- [38 PPL plateau is training dynamics](decisions/2026-05-20-training-dynamics-bottleneck.md) — batch size 65K vs speedrun 262K+ is primary gap; plan: grad_accum=64 ablation

## Recent Learnings
- [U-Net skip stack imbalance for odd n_layer](learnings/2026-05-20-unet-skip-odd-nlayer.md) — push uses floor(n/2), pop must use ceil(n/2); middle block is standalone for odd n_layer
- [Compiled model checkpoint has _orig_mod. prefix on state_dict keys](learnings/2026-05-19-compiled-model-checkpoint-orig-mod.md) — torch.compile(model).state_dict() returns _orig_mod.* prefixed keys; fix: save raw_model.state_dict() and strip prefix on load
- [best_val_ppl not tracked for stage1 runs](learnings/2026-04-30-best-val-ppl-stage1.md) — stage1 best_val_ppl stayed inf; fixed in train.py + get_final_val_ppl() CSV fallback
- [plot.py Unicode crash on Windows](learnings/2026-04-30-plot-unicode-windows.md) — em-dashes and arrows caused cp1252 UnicodeEncodeError; replaced with ASCII
- [CUDA OOM from VRAM fragmentation between runs](learnings/2026-05-01-oom-fragmentation-qknorm.md) — stage1_qknorm OOM at step 151; fixed empty_cache, multi-tier fallback, AcceleratorError catch, pipeline skip+continue
- [Duplicate pipeline processes from repeated restarts](learnings/2026-05-02-duplicate-pipeline-processes.md) — two simultaneous orchestrators crashed the machine; use WmiObject not Get-Process to detect cross-session python processes
- [GQA crashes — torch._dynamo interceptor not reset after failed compile](learnings/2026-05-02-gqa-dynamo-not-reset.md) — compile probe failed on Windows; dynamo interceptor left live on raw_model; GQA repeat_interleave triggered silent C++ deadlock; fixed by torch._dynamo.reset() in except block
- [GQA n_layer=16 requires gradient checkpointing on 6 GB VRAM](learnings/2026-05-02-gqa-gradient-checkpointing.md) — nvlddmkm Event 153 kills process at kernel level; n_layer=16 activation memory exceeds 6 GB; fixed by torch.utils.checkpoint wrapping each Block in GPT.forward()
- [CSV appends on fresh run — fixed by deleting before CsvLogger creation](learnings/2026-05-18-csv-appends-on-fresh-run.md) — CsvLogger always opens in append mode; fresh restarts produced repeated step sequences; fixed by deleting train_log.csv when not resuming from checkpoint
- [Weight-tied embedding std=1.0 causes astronomically high initial perplexity](learnings/2026-05-18-tied-embedding-init-high-ppl.md) — no _init_weights() in model.py means nn.Embedding uses std=1.0; logit std ≈ 27.7 causes CE ≈ 497 nats at init; needs user approval to add _init_weights()
- [Added _init_weights to GPT — fixes astronomically high initial PPL](learnings/2026-05-18-weight-init-fixed.md) — _init_weights sets Linear/Embedding to N(0, 0.02); residual projections scaled by 1/sqrt(2*n_layer); initial CE now ≈ 10.8 nats as expected
