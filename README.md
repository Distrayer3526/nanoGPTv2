# nanoGPTv2 Ablation Harness

A fully autonomous training and experimentation harness that runs a sequence of nanoGPT ablation experiments end-to-end on a single RTX 4050 laptop GPU (6 GB VRAM). Two pipelines: System 1 (exploration) runs 7 orthogonal Stage 1 identification runs at 75 M tokens each, auto-selects the top 3 improvements over baseline, and runs 3 progressive combination validation runs at 150 M tokens before exiting with `EXPLORATION_RESULTS.md`. System 2 (ablations) runs 4 sequential ablation runs producing val PPL curves, loss curves, a PPL comparison chart, and a HuggingFace-ready submission checkpoint. Once started, either pipeline requires no human input until completion.

## Commands

| Action | Command |
|---|---|
| Smoke test | `python run_exploration.py --model shakespeare` |
| Exploration (System 1) | `python run_exploration.py` |
| Ablations (System 2) | `python run_ablations.py` |
| Single run | `python train.py --config configs/<file>.py --model <name>` |
| Plot | `python plot.py --runs <names>` |
| Submission prep | `python prepare_submission.py --run <name>` |
| Lint | `flake8 .` |

## Source of truth

- Requirements and scope: `SPEC.md`
- Coding conventions and rules: `CLAUDE.md`
- Implementation plan: `PLAN.md`
- Project knowledge base: `wiki/`
