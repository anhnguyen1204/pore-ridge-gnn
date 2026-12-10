"""Where are the errors? Split test edges by the ground-truth degree of their endpoints.

    python scripts/error_by_degree.py                       # runs/base_seed0.pt
    python scripts/error_by_degree.py --ckpt runs/base_seed1.pt

An undirected candidate edge is "minutia-incident" if either endpoint has ground-truth
degree >= 3 (a bifurcation/crossing); otherwise it is "ordinary". The two groups
partition the candidate set. The threshold is the checkpoint's validation-selected
one (same rule as scripts/eval_runs.py), and counts are POOLED over the 30 test
images, since the minutia group is too small per image for per-image rates.
"""

import argparse

import numpy as np
import torch

from eval_runs import load_for_eval, val_threshold, graphs_for, DEVICE   # sets cwd/sys.path
from helper import load_split


@torch.no_grad()
def edge_table(model, graphs):
    """Concatenated (prob, label, minutia_incident) over all undirected test edges."""
    probs, labels, minutia = [], [], []
    for data in graphs:
        d = data.clone()
        d.batch = torch.zeros(d.num_nodes, dtype=torch.long)
        d = d.to(DEVICE)
        p = torch.sigmoid(model(d)).cpu().numpy()
        M = len(p) // 2
        y = d.y.cpu().numpy()[:M] > 0.5
        ei = d.edge_index.cpu().numpy()[:, :M]
        # GT degree from the positive candidate edges (every GT edge is a candidate
        # at gamma=5: retention is 100%, see scripts/candidate_stats.py).
        deg = np.bincount(ei[:, y].ravel(), minlength=d.num_nodes)
        probs.append((p[:M] + p[M:]) / 2)
        labels.append(y)
        minutia.append(np.maximum(deg[ei[0]], deg[ei[1]]) >= 3)
    return np.concatenate(probs), np.concatenate(labels), np.concatenate(minutia)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/base_seed0.pt')
    args = ap.parse_args()

    split = load_split()
    model, gamma, k, upv, _ = load_for_eval(args.ckpt)
    _, thr = val_threshold(model, gamma, k, upv, split)
    probs, labels, minutia = edge_table(model, graphs_for(split['test_ids'], gamma, k, upv))
    pred = probs >= thr

    print(f'{args.ckpt}  threshold {thr:.4f} (val-selected), pooled over '
          f'{len(split["test_ids"])} test images\n')
    print(f'{"group":28s} {"GT edges":>9s} {"DR %":>7s} {"FDR %":>7s} {"misses":>7s}')
    misses = {}
    for name, g in [('incident to degree>=3 pore', minutia), ('between degree<=2 pores', ~minutia)]:
        tp = int((pred & labels & g).sum())
        fp = int((pred & ~labels & g).sum())
        fn = int((~pred & labels & g).sum())
        misses[name] = fn
        print(f'{name:28s} {tp + fn:>9d} {100 * tp / max(tp + fn, 1):>7.2f} '
              f'{100 * fp / max(tp + fp, 1):>7.2f} {fn:>7d}')
    n_gt = int(labels.sum())
    n_min = int((labels & minutia).sum())
    total_miss = sum(misses.values())
    print(f'\nminutia-incident share of GT edges : {100 * n_min / n_gt:.1f}%')
    print(f'minutia-incident share of misses   : '
          f'{100 * misses["incident to degree>=3 pore"] / max(total_miss, 1):.1f}%')


if __name__ == '__main__':
    main()
