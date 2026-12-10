# Pore-Based Fingerprint Ridge Reconstruction with a GNN

CIS 6930 Generative AI (USF, Fall 2026) course project — Anh Quang Nguyen.
Report: [`report/Nguyen_report.pdf`](report/Nguyen_report.pdf).

Given a high-resolution fingerprint and its sweat-pore locations, predict which pairs
of pores are joined by a ridge. Every pore pair closer than `gamma * d_bar` is a
candidate edge; a truncated ResNet-18 produces a feature map that is bilinearly
sampled along each candidate, and a graph neural network (TransformerConv node
updates alternating with MLP edge updates) classifies each candidate as ridge /
not ridge. Trained on 24 PolyU-HRF DB II fingerprints, tested on the 30 DBI-A images
(a different acquisition session):

| Method (30 DBI-A test images) | DR % ↑ | FDR % ↓ | F1 % ↑ |
|---|---|---|---|
| MST baseline (Pamplona Segundo & de Paula Lemes, CVPRW 2015), published | 94.1 | 3.9 | 95.1 |
| **Ours**, mean ± std over seeds 0, 1 | **98.49 ± 0.14** | **2.17 ± 0.25** | **98.16 ± 0.20** |

DR = detection rate (recall), FDR = false discovery rate (1 − precision); threshold
chosen on validation, scores averaged per test image. The MST row is quoted from its
paper under a different protocol; see the report, Sec. 4 and 7.

## Install

Python 3.12+ (developed on 3.14), one CUDA GPU recommended (CPU works for the smoke test).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # versions pinned
```

## Smoke test (start here)

```bash
python scripts/smoke_test.py
```

Trains the full model for 2 epochs on a tiny dataset, reloads the checkpoint and
scores it with the real evaluation code. Runs in about 20–30 s on a CPU. On a clean
clone it uses a generated synthetic dataset (`scripts/make_synthetic_data.py`), because
the PolyU-HRF images are licensed and not included; once the real data is in place
(see [DATA.md](DATA.md)) it automatically uses a 2-source / 4-image subset of it
instead. The printed scores are meaningless after 2 epochs — the test checks that
every stage runs.

## Reproduce the headline result

Requires the real data ([DATA.md](DATA.md)) and a GPU.

```bash
python src/run_sweep.py --only base --seeds 0,1 && python scripts/eval_runs.py --runs 'runs/base_seed*.pt'
```

This trains the two headline runs (150 epochs each, config from
[`configs/sweep.toml`](configs/sweep.toml)) and prints Table 2 of the report plus the
mean ± std line. Retraining on different hardware is not bit-identical (PyG's scatter
ops are non-deterministic on GPU), so expect run-to-run differences of the size of
the seed spread (~0.3 F1), not exact equality. Scoring existing checkpoints *is*
deterministic: re-running `eval_runs.py` reproduced every stored number to 1e-8.

## Every experiment in the report

All 48 planned runs are declared in [`configs/sweep.toml`](configs/sweep.toml) (one
base config + one override per run). 27 were run; `python src/run_sweep.py --list`
shows which. Each run writes `runs/{name}_seed{n}.pt` (weights, full config, seed,
loss/F1 history) and a log.

| Report item | Command |
|---|---|
| Tables 2, 4, 5 (main, ablations, sweeps) | `python scripts/eval_runs.py` → `runs/eval_summary.json` |
| Table 1 + bridge analysis (γ, no model) | `python scripts/candidate_stats.py` |
| Table 3 (errors by node degree) | `python scripts/error_by_degree.py --ckpt runs/base_seed0.pt` |
| Failure analysis (d_h=256 divergence, best epochs) | `python scripts/training_summary.py` |
| Train any single run | `python src/run_sweep.py --only abl_stride8` |

`runs/eval_summary.json` is committed: it is the exact output of `eval_runs.py` that the
report's tables were filled from. Checkpoints (~5 MB each, 150 MB total) are not
committed.

## Seeds

`src/train1.py --seed N` seeds Python, NumPy, PyTorch (CPU+CUDA) and the DataLoader
generator; worker RNGs derive from it. The seed is printed at start-up and stored in
the checkpoint, along with every hyperparameter and (for runs made after this was
added) the GPU name and torch version.

## Layout

```
src/
  helper.py         data I/O, candidate graph, edge features, augmentation, online cropping
  architecture.py   ResNet-18 backbone + RidgeGraphNet (TransformerConv / edge-MLP rounds)
  losses.py         class-balanced BCE + node-degree prior, best-F1 threshold sweep
  train1.py         training entry point (one run)
  run_sweep.py      runs the manifest in configs/sweep.toml
  model_loader.py   rebuild a model from a checkpoint
scripts/
  eval_runs.py          evaluation protocol (val-selected threshold -> test scores)
  error_by_degree.py    Table 3
  candidate_stats.py    Table 1 and the gamma/bridge analysis
  training_summary.py   per-run training curves summary
  smoke_test.py         end-to-end check on tiny data
  make_synthetic_data.py  synthetic data in the real on-disk layout
configs/sweep.toml  every run's configuration
fingerprint_tracing_split.json  train/val split by source fingerprint (ids only)
runs/eval_summary.json          evaluation output behind the report's tables
report/             LaTeX source and PDF of the report
visualization/      figure-generation scripts and exploratory notebooks (not used for any number)
```

All scripts are run from the repository root. Set `PORE_DATA_ROOT=/path/to/data` to
read the data from somewhere other than the repository root.

## Provenance and AI use

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for what is mine and what is not. Claude Code
(Anthropic) was used as a coding assistant; details in the report's AI tool declaration.
