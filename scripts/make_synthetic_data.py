"""Generate a tiny synthetic dataset in the exact on-disk layout of the real one.

    python scripts/make_synthetic_data.py OUT_DIR [--seed 0]

Exists so the smoke test runs on a clean clone: the real PolyU-HRF images are
licensed and are not distributed with this repository (see DATA.md). The synthetic
fingerprints are wavy parallel ridges (dark) with pores (bright dots) placed along
each ridge centreline; consecutive pores on a ridge are joined by a GT edge. A few
ridge pairs are merged into a bifurcation so degree-3 pores exist too.

This data is for checking that the pipeline RUNS end to end, not for measuring
anything: no number in the report comes from it.

Layout written (mirrors the repo root):
  fingerprint_tracing/ground_truth/template_im/{stem}.jpg     640x480 sources (train)
  fingerprint_tracing/ground_truth/template_ann_txt/{stem}.txt  pores, one "y x" per row
  fingerprint_tracing/annotated/template_edges/{stem}.txt       edges, "i j" index pairs
  PoreGroundTruthSampleimage/{id}.bmp                          320x240 val/test crops
  PoreGroundTruthMarked/{id}.txt, PoreGroundTruthEdge/{id}.txt
  fingerprint_tracing_split.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

RIDGE_SPACING = 12.0      # px between ridge centrelines
PORE_STEP = 15.0          # px between consecutive pores along a ridge (arc length)


def make_fingerprint(W, H, rng):
    """One synthetic print -> (uint8 image [H,W], pores (y,x) [N,2], edges [E,2])."""
    amp = rng.uniform(6, 20)                     # ridge waviness
    period = rng.uniform(150, 300)
    phase = rng.uniform(0, 2 * np.pi)
    tilt = rng.uniform(-0.15, 0.15)

    def ridge_y(n, x):
        return n * RIDGE_SPACING + amp * np.sin(2 * np.pi * x / period + phase) + tilt * x

    pores, edges = [], []
    n_lo = int(np.floor(-(amp + abs(tilt) * W) / RIDGE_SPACING)) - 1
    n_hi = int(np.ceil((H + amp + abs(tilt) * W) / RIDGE_SPACING)) + 1
    for n in range(n_lo, n_hi):
        x = rng.uniform(0, PORE_STEP)
        prev = None
        while x < W:
            y = ridge_y(n, x)
            if 1 <= y < H - 1 and 1 <= x < W - 1:
                idx = len(pores)
                pores.append((y + rng.normal(0, 0.7), x + rng.normal(0, 0.7)))
                if prev is not None:
                    edges.append((prev, idx))
                prev = idx
            else:
                prev = None
            slope = (ridge_y(n, x + 1) - ridge_y(n, x))
            x += PORE_STEP / np.sqrt(1 + slope ** 2) * rng.uniform(0.8, 1.2)
    pores = np.array(pores, dtype=np.float32)

    # A few bifurcations: join a pore to the nearest pore on the next ridge.
    for i in rng.choice(len(pores), size=max(1, len(pores) // 150), replace=False):
        d = np.linalg.norm(pores - pores[i], axis=1)
        d[i] = np.inf
        j = int(np.argmin(np.where(d > RIDGE_SPACING * 0.6, d, np.inf)))
        if d[j] < 2 * RIDGE_SPACING:
            edges.append((int(i), j))
    edges = np.array(sorted({tuple(sorted(e)) for e in edges}), dtype=np.int64)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    phi = (yy - amp * np.sin(2 * np.pi * xx / period + phase) - tilt * xx) / RIDGE_SPACING
    img = 175 - 95 * np.clip(np.cos(2 * np.pi * phi), 0, 1) ** 2
    for (py, px) in pores:                                     # bright pore dots
        img += 70 * np.exp(-((yy - py) ** 2 + (xx - px) ** 2) / (2 * 1.3 ** 2))
    img += rng.normal(0, 8, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), pores, edges


def write_graph(pores, edges, pore_path, edge_path):
    np.savetxt(pore_path, pores, fmt='%.2f')
    np.savetxt(edge_path, edges, fmt='%d')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n-train', type=int, default=2, help='640x480 training sources')
    ap.add_argument('--n-val', type=int, default=2, help='320x240 validation crops')
    ap.add_argument('--n-test', type=int, default=2, help='320x240 test crops')
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    root = args.out

    src_im = root / 'fingerprint_tracing/ground_truth/template_im'
    src_pr = root / 'fingerprint_tracing/ground_truth/template_ann_txt'
    src_ed = root / 'fingerprint_tracing/annotated/template_edges'
    crop_im, crop_pr, crop_ed = (root / 'PoreGroundTruthSampleimage',
                                 root / 'PoreGroundTruthMarked', root / 'PoreGroundTruthEdge')
    for d in (src_im, src_pr, src_ed, crop_im, crop_pr, crop_ed):
        d.mkdir(parents=True, exist_ok=True)

    stems = [f'syn{i}' for i in range(args.n_train)]
    for stem in stems:
        img, pores, edges = make_fingerprint(640, 480, rng)
        Image.fromarray(img).save(src_im / f'{stem}.jpg', quality=95)
        write_graph(pores, edges, src_pr / f'{stem}.txt', src_ed / f'{stem}.txt')

    # ids follow the real convention: test 1.., val from 247..
    test_ids = list(range(1, args.n_test + 1))
    val_ids = list(range(247, 247 + args.n_val))
    for i in test_ids + val_ids:
        img, pores, edges = make_fingerprint(320, 240, rng)
        Image.fromarray(img).save(crop_im / f'{i}.bmp')
        write_graph(pores, edges, crop_pr / f'{i}.txt', crop_ed / f'{i}.txt')

    split = dict(train_sources=stems, val_sources=[], val_ids=val_ids, test_ids=test_ids)
    (root / 'fingerprint_tracing_split.json').write_text(json.dumps(split, indent=1))
    print(f'synthetic data: {len(stems)} train sources, {len(val_ids)} val, '
          f'{len(test_ids)} test -> {root}')


if __name__ == '__main__':
    main()
