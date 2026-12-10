"""Score trained checkpoints under the report's evaluation protocol.

    python scripts/eval_runs.py                                   # every runs/*.pt
    python scripts/eval_runs.py --runs 'runs/base_seed*.pt'       # a subset
    python scripts/eval_runs.py --runs X.pt --out /tmp/summary.json

Protocol (identical to train1.py's final test readout, and to Sec. 4 of the report):
  1. each undirected candidate edge is scored as the mean of its two directed
     probabilities;
  2. the decision threshold is swept on the POOLED validation edges (54 crops from
     6 held-out source fingerprints) to maximise F1 -- test never enters this;
  3. that threshold is applied unchanged to the 30 test images; DR/FDR/F1 are
     computed per image and averaged (macro, what the report tables show). The
     pooled (micro) scores are also written, as pool_*.

Why recompute rather than read the numbers stored in each checkpoint: train1.py
stores POOLED test scores, the report quotes per-image averages; the two differ.

Graphs are cached per (gamma, k, use_profile_var), so scoring all 27 checkpoints
takes about a minute on one GPU.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))

from helper import load_graph_by_id, load_split   # noqa: E402
from losses import best_f1_sweep                  # noqa: E402
from model_loader import load_checkpoint          # noqa: E402

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

_GRAPH_CACHE = {}


def graphs_for(ids, gamma, k, use_profile_var):
    key = (tuple(ids), float(gamma), int(k), bool(use_profile_var))
    if key not in _GRAPH_CACHE:
        _GRAPH_CACHE[key] = [
            load_graph_by_id(i, gamma=gamma, k=k, use_profile_var=use_profile_var)
            for i in ids
        ]
    return _GRAPH_CACHE[key]


@torch.no_grad()
def per_image_probs(model, graphs):
    """[(probs, labels)] per image, each undirected edge scored once.

    to_bidirectional lays out the M forward copies first and the M reversed copies
    second, so probs[:M] and probs[M:] are the two directions of the same edges.
    """
    out = []
    for data in graphs:
        d = data.clone()
        d.batch = torch.zeros(d.num_nodes, dtype=torch.long)
        d = d.to(DEVICE)
        probs = torch.sigmoid(model(d)).cpu().numpy()
        M = len(probs) // 2
        out.append(((probs[:M] + probs[M:]) / 2, d.y.cpu().numpy()[:M]))
    return out


def counts(probs, labels, thr):
    """(TP, FP, FN) at threshold thr."""
    pred = probs >= thr
    lab = labels > 0.5
    return (int((pred & lab).sum()), int((pred & ~lab).sum()), int((~pred & lab).sum()))


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)


def val_threshold(model, gamma, k, upv, split):
    """Best-F1 threshold on pooled validation edges -> (val_f1, thr)."""
    vpl = per_image_probs(model, graphs_for(split['val_ids'], gamma, k, upv))
    v_probs = np.concatenate([p for p, _ in vpl])
    v_labels = np.concatenate([l for _, l in vpl])
    return best_f1_sweep(v_probs, v_labels)


def score(model, gamma, k, upv, split):
    val_f1, thr = val_threshold(model, gamma, k, upv, split)

    tpl = per_image_probs(model, graphs_for(split['test_ids'], gamma, k, upv))
    # macro: per-image rates, then averaged -- what the report's tables show
    per = np.array([prf(*counts(p, l, thr)) for p, l in tpl])
    macro_p, macro_r, macro_f1 = per.mean(axis=0)
    # pooled: one contingency table over all test edges -- what the checkpoint stores
    tot = np.sum([counts(p, l, thr) for p, l in tpl], axis=0)
    pool_p, pool_r, pool_f1 = prf(*tot)

    return dict(thr=thr, val_f1=val_f1,
                dr=100 * macro_r, fdr=100 * (1 - macro_p), f1=100 * macro_f1,
                pool_dr=100 * pool_r, pool_fdr=100 * (1 - pool_p), pool_f1=100 * pool_f1)


def load_for_eval(path):
    """(model, gamma, k, use_profile_var, raw checkpoint dict) for one checkpoint.

    The training config is read from the RAW checkpoint: gamma and use_profile_var
    are swept, so falling back to defaults would score a gamma=7 run on a gamma=5
    candidate set, or a profile_var-ablated run with the feature switched back on.
    """
    model, ml_meta = load_checkpoint(str(path))
    model.to(DEVICE).eval()
    meta = ml_meta['ckpt']
    upv = meta['use_profile_var'] if 'use_profile_var' in meta else True
    return model, meta['gamma'], meta['k'], upv, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--runs', default='runs/*.pt', help='glob of checkpoints to score')
    ap.add_argument('--out', default='runs/eval_summary.json', help='where to write the JSON')
    args = ap.parse_args()

    split = load_split()
    gpu = torch.cuda.get_device_name(0) if DEVICE == 'cuda' else None
    print(f'device: {DEVICE}' + (f' ({gpu})' if gpu else '') +
          f'   val crops: {len(split["val_ids"])}   test images: {len(split["test_ids"])}\n')
    hdr = (f'{"checkpoint":28s} {"g":>2s} {"ep":>4s} {"thr":>5s} {"valF1":>6s} '
           f'{"DR":>6s} {"FDR":>5s} {"F1":>6s} | {"poolF1":>6s}')
    print(hdr)
    print('-' * len(hdr))

    paths = sorted(glob.glob(args.runs))
    if not paths:
        raise SystemExit(f'no checkpoints match {args.runs!r}')

    results = {}
    for path in paths:
        model, gamma, k, upv, meta = load_for_eval(path)
        r = score(model, gamma, k, upv, split)
        name = Path(path).stem
        results[name] = r
        print(f'{name:28s} {gamma:>2g} {meta.get("epochs", 0):>4d} {r["thr"]:>5.3f} '
              f'{100*r["val_f1"]:>6.2f} {r["dr"]:>6.2f} {r["fdr"]:>5.2f} {r["f1"]:>6.2f} | '
              f'{r["pool_f1"]:>6.2f}')

    # Seed spread of the headline config: the yardstick for every single-seed delta.
    base = sorted(n for n in results if n.startswith('base_seed'))
    if len(base) >= 2:
        arr = np.array([[results[n]['dr'], results[n]['fdr'], results[n]['f1']] for n in base])
        print(f'\nbase, n={len(base)} seeds: DR {arr[:,0].mean():.2f}+-{arr[:,0].std(ddof=1):.2f}  '
              f'FDR {arr[:,1].mean():.2f}+-{arr[:,1].std(ddof=1):.2f}  '
              f'F1 {arr[:,2].mean():.2f}+-{arr[:,2].std(ddof=1):.2f} (sample std)')
        print(f'base F1 range {arr[:,2].min():.2f}..{arr[:,2].max():.2f} '
              f'({arr[:,2].max()-arr[:,2].min():.2f} points): a single-seed delta smaller '
              f'than this is not resolvable')

    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=1)
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
