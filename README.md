# Fingerprint Pore-Connectivity

Given a fingerprint image and its detected pores (minutiae-like keypoints), predict
which pairs of pores are connected by a ridge. Framed as binary edge classification
on a graph: pores are nodes, candidate ridge connections are edges, and a GNN scores
each candidate edge as a true ridge connection or not.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Requires CUDA for reasonable training speed (auto-detected; falls back to CPU).

## Data

- `PoreGroundTruthSampleimage/`, `PoreGroundTruthMarked/`, `PoreGroundTruthEdge/` —
  320×240 image/pore/edge triples, one file per sample id. Only validation (247–300)
  and test (1–30) ids are present; training reads the 640×480 sources instead (below).
- `fingerprint_tracing/` — 640×480 source fingerprints, cropped online at train time.
- `fingerprint_tracing_split.json` — train/val source-id split (source-grouped, so no
  fingerprint appears in both).

All scripts assume the repo root as the working directory (relative data paths).

## Training

```bash
python src/train1.py --angle-mode theta --seed 0
```

Key options (see `python src/train1.py --help` for the rest):

| flag | default | meaning |
|---|---|---|
| `--angle-mode` | `theta` | edge-direction encoding; `theta` beats the older `2theta` |
| `--epochs` | 200 | training epochs |
| `--seed` | 0 | random seed |
| `--crop-rot-max` | 45.0 | max tilt (degrees) for online source cropping |
| `--crop-rot-p` | 0.5 | probability a crop is tilted vs. axis-aligned |
| `--save-path` | `runs/{angle-mode}_sourcecrop_seed{seed}.pt` | checkpoint output path |

Each run saves the best-val-F1 checkpoint to `runs/`, containing the model weights,
architecture metadata, hyperparameters, and train/val loss + F1 history, plus a final
test-set DR/FDR/F1 readout (Discovery Rate = recall, False Discovery Rate = 1−precision)
at the val-selected threshold.

## Evaluating a checkpoint

```python
import sys; sys.path.insert(0, 'src')
from model_loader import load_checkpoint
from helper import load_graph_by_id
from torch_geometric.loader import DataLoader

model, meta = load_checkpoint('runs/theta_sourcecrop_seed2.pt')
graph = load_graph_by_id(1, gamma=5, k=meta['k'],
                         double_angle=(meta['angle_mode'] == '2theta'))
batch = next(iter(DataLoader([graph], batch_size=1)))
probs = model(batch).sigmoid()  # per-directed-edge probability
```

Forward/reverse directed-edge probabilities should be averaged per undirected edge
(see the eval loops in `src/train1.py` for the exact pattern).

## Repo layout

- `src/` — all code: `helper.py` (data/graph construction, augmentation),
  `architecture.py` (model), `losses.py` (loss + metrics), `train1.py` (training
  entry point), `model_loader.py` (checkpoint loading).
- `visualization/` — analysis/figure notebooks, not part of training.
- `runs/` — checkpoints + logs, one per angle-mode/crop/seed sweep.
