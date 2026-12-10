# Contributions

This repository does not fork an existing model codebase; no external code is
included. The ground-truth ridge-edge annotations come from the research group.

| Component | Origin | What I changed |
| --- | --- | --- |
| Fingerprint images, pore locations | PolyU-HRF DBI/DB II (Zhao et al., PR 2010); pore annotations from Wang et al. 2017 and Teixeira & Leite, TPAMI 2017 | Unmodified; not redistributed (see DATA.md) |
| Ridge-edge (pore-connectivity) annotations | Research group | Unmodified |
| ResNet-18 + ImageNet weights | torchvision 0.27 | Truncated after layer2; layer2 dilated to keep stride 4; 1-channel conv1 initialised by averaging RGB filters; added 1×1 projection (`src/architecture.py`) |
| TransformerConv layer | PyTorch Geometric 2.7 | Unmodified layer; wrapped in my residual node update (`src/architecture.py`) |
| Candidate graph, edge features (k samples + length/angle/intensity variance), bidirectional encoding, edge-update MLP, model | Mine | Written from scratch (`src/helper.py`, `src/architecture.py`) |
| Loss: class-balanced BCE + node-degree prior | Mine | Written from scratch (`src/losses.py`) |
| Online tilted source cropping, topology-aware pore augmentation (drop+bridge, add-by-split) | Mine | Written from scratch (`src/helper.py`) |
| Training loop, sweep manifest and runner | Mine | Written from scratch (`src/train1.py`, `src/run_sweep.py`, `configs/sweep.toml`) |
| Evaluation protocol and analysis scripts | Mine | Written from scratch (`scripts/eval_runs.py`, `error_by_degree.py`, `candidate_stats.py`, `training_summary.py`) |
| Smoke test, synthetic data generator | Mine | Written from scratch (`scripts/smoke_test.py`, `scripts/make_synthetic_data.py`) |
| MST baseline (Pamplona Segundo & de Paula Lemes, CVPRW 2015) | Published paper | Numbers quoted; not re-implemented |

AI assistance: Claude Code (Anthropic) was used throughout as a coding assistant and to
draft the report and documentation — see the AI tool declaration in the report.
