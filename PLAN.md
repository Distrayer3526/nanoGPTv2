# Project Plan — nanoGPTv2 Ablation Harness

## Wave 1 — Foundation (no dependencies)
<!-- Tasks that can run in parallel from day one -->

### Task: model.py — GPT architecture
depends-on: []
files-read: [SPEC.md, configs/base_config.py]
files-write: [model.py]
verify: python -c "from model import GPT; import torch; m = GPT.from_config('stage1_baseline'); x = torch.zeros(1,1024,dtype=torch.long); logits,_ = m(x); assert logits.shape == (1,1024,50257), f'bad shape {logits.shape}'"
status: [ ] pending

### Task: configs/base_config.py — shared defaults
depends-on: []
files-read: [SPEC.md]
files-write: [configs/base_config.py]
verify: python -c "from configs.base_config import BASE_CONFIG; assert BASE_CONFIG['seq_len'] == 1024"
status: [ ] pending

### Task: configs/exploration_runs.py — Stage 1 RunConfigs
depends-on: [configs/base_config.py]
files-read: [SPEC.md, configs/base_config.py]
files-write: [configs/exploration_runs.py]
verify: python -c "from configs.exploration_runs import EXPLORATION_RUNS; assert len(EXPLORATION_RUNS) == 8"
status: [ ] pending

### Task: configs/ablation_runs.py — 4 ablation RunConfigs
depends-on: [configs/base_config.py]
files-read: [SPEC.md, configs/base_config.py]
files-write: [configs/ablation_runs.py]
verify: python -c "from configs.ablation_runs import ABLATION_RUNS; assert len(ABLATION_RUNS) == 4"
status: [ ] pending

---

## Wave 2 — Core Features (depends on Wave 1)
<!-- Tasks that build on the foundation -->

### Task: train.py — single-run training loop
depends-on: [model.py, configs/base_config.py]
files-read: [SPEC.md, model.py, configs/base_config.py]
files-write: [train.py]
verify: python run_exploration.py --model shakespeare
status: [ ] pending

### Task: plot.py — loss and PPL curves
depends-on: [train.py]
files-read: [SPEC.md]
files-write: [plot.py]
verify: python plot.py --runs stage1_baseline && ls outputs/stage1_baseline_loss_curve.png outputs/stage1_baseline_ppl_curve.png
status: [ ] pending

### Task: parameter count assertions
depends-on: [model.py, configs/exploration_runs.py, configs/ablation_runs.py]
files-read: [SPEC.md, model.py]
files-write: [train.py]
verify: python -c "from model import GPT; m=GPT.from_config('stage1_baseline'); assert sum(p.numel() for p in m.parameters())==96169984"
status: [ ] pending

### Task: checkpointing and resume logic
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: python train.py --config configs/exploration_runs.py --model stage1_baseline --kill-at-step 50; python train.py --config configs/exploration_runs.py --model stage1_baseline
status: [ ] pending

### Task: plateau early stopping
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: inject frozen val_ppl for 700 steps; confirm run_state.json status == "early_stopped"
status: [ ] pending

### Task: OOM fallback
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: confirm harness retries with batch_size=16 grad_accum=8 on CUDA OOM
status: [ ] pending

### Task: throughput monitoring + Windows notification
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: simulate tokens_per_sec=0 for 2 consecutive steps; confirm Windows notification fires and training halts
status: [ ] pending

### Task: unexpected error handling
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: raise deliberate exception; confirm NEEDS_ATTENTION.txt written, notification fires, pipeline halts
status: [ ] pending

### Task: logit slicing in load_model()
depends-on: [model.py]
files-read: [SPEC.md, model.py]
files-write: [model.py]
verify: python -c "from model import load_model; import torch; logits = load_model('runs/shakespeare'); assert logits(torch.zeros(1,1024,dtype=torch.long)).shape[-1] == 50257"
status: [ ] pending

### Task: knowledge distillation (--teacher flag)
depends-on: [train.py]
files-read: [SPEC.md, train.py]
files-write: [train.py]
verify: python run_ablations.py --teacher SmolLM2-1.7B --model final; confirm combined loss = CE + 0.5*KL; confirm teacher no-grad
status: [ ] pending

---

## Wave 3 — Integration and Polish (depends on Wave 2)
<!-- Tasks that connect and refine -->

### Task: run_exploration.py — System 1 orchestrator
depends-on: [train.py, plot.py, configs/exploration_runs.py]
files-read: [SPEC.md, train.py, configs/exploration_runs.py]
files-write: [run_exploration.py]
verify: python run_exploration.py; confirm EXPLORATION_RESULTS.md written; exit code 0
status: [ ] pending

### Task: run_ablations.py — System 2 orchestrator
depends-on: [train.py, plot.py, configs/ablation_runs.py]
files-read: [SPEC.md, train.py, configs/ablation_runs.py]
files-write: [run_ablations.py]
verify: python run_ablations.py; confirm all 4 run_state.json status == completed; outputs/comparison_ppl.png exists
status: [ ] pending

### Task: prepare_submission.py
depends-on: [run_ablations.py]
files-read: [SPEC.md]
files-write: [prepare_submission.py]
verify: python prepare_submission.py --run <best_run>; python evaluate.py --model_dir submission/ prints PPL number
status: [ ] pending

### Task: LaTeX milestone report template
depends-on: [run_ablations.py]
files-read: [SPEC.md]
files-write: [submission/milestone_report.tex]
verify: confirm no unfilled placeholders after ablation runs complete
status: [ ] pending

### Task: PPL comparison chart
depends-on: [run_ablations.py, plot.py]
files-read: [SPEC.md, plot.py]
files-write: [plot.py]
verify: ls outputs/comparison_ppl.png; confirm one line per run, legend matches run names
status: [ ] pending

---

## Completed
<!-- Move tasks here when committed and verified -->

---

<!-- Task template — copy for each task:
### Task: [name]
depends-on: []
files-read: []
files-write: []
verify: [exact command or test to run]
status: [ ] pending
-->
