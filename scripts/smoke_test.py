"""End-to-end smoke test: train for 2 epochs on a tiny dataset, then evaluate.

    python scripts/smoke_test.py            # real-data subset if present, else synthetic
    python scripts/smoke_test.py --synthetic

Runs the real code paths -- online source cropping, all augmentations, graph
construction, the full model, the loss, best-F1 threshold selection on validation,
checkpoint save, checkpoint reload, and scoring with scripts/eval_runs.py -- on:
  * a tiny subset of the real data (2 train sources, 4 val crops, 4 test images)
    when the PolyU-HRF files are present in the repo root (see DATA.md), or
  * a generated synthetic dataset (scripts/make_synthetic_data.py) otherwise, so
    it also works on a clean clone.
Takes ~1-3 minutes on a CPU. Nothing is written inside the repository; everything
goes to a temporary directory that is deleted afterwards (use --keep to inspect).

The numbers it prints are meaningless (2 epochs, a handful of images); the test
passes if every stage completes and produces a well-formed result.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REAL_DIRS = ['PoreGroundTruthSampleimage', 'PoreGroundTruthMarked', 'PoreGroundTruthEdge',
             'fingerprint_tracing']


def real_data_present():
    return all((REPO / d).is_dir() for d in REAL_DIRS) and \
        any((REPO / 'fingerprint_tracing/ground_truth/template_im').glob('*.jpg'))


def make_real_subset(root):
    """Symlink the real data into root and write a reduced split next to it."""
    for d in REAL_DIRS:
        (root / d).symlink_to(REPO / d)
    split = json.loads((REPO / 'fingerprint_tracing_split.json').read_text())
    small = dict(train_sources=split['train_sources'][:2], val_sources=split['val_sources'][:1],
                 val_ids=split['val_ids'][:4], test_ids=list(range(1, 5)))
    (root / 'fingerprint_tracing_split.json').write_text(json.dumps(small))


def run(cmd, env):
    print('$', ' '.join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, cwd=REPO, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', action='store_true', help='force synthetic data')
    ap.add_argument('--keep', action='store_true', help='keep the temporary directory')
    args = ap.parse_args()

    t0 = time.time()
    tmp = Path(tempfile.mkdtemp(prefix='pore_smoke_'))
    data_root, ckpt, summary = tmp / 'data', tmp / 'smoke.pt', tmp / 'summary.json'
    data_root.mkdir()
    env = {**os.environ, 'PORE_DATA_ROOT': str(data_root), 'PYTHONHASHSEED': '0'}
    try:
        if real_data_present() and not args.synthetic:
            print('[1/3] data: tiny subset of the real dataset')
            make_real_subset(data_root)
        else:
            print('[1/3] data: synthetic (real PolyU-HRF files not found -- see DATA.md)')
            run([sys.executable, 'scripts/make_synthetic_data.py', data_root], env)

        print('\n[2/3] train: 2 epochs, headline architecture, no ImageNet download')
        run([sys.executable, 'src/train1.py', '--epochs', 2, '--samples-per-source', 2,
             '--feature-stride', 4, '--num-workers', 2, '--seed', 0,
             '--save-path', ckpt], env)

        print('\n[3/3] evaluate: reload checkpoint, val-selected threshold, test scores')
        run([sys.executable, 'scripts/eval_runs.py', '--runs', ckpt, '--out', summary], env)

        res = json.loads(summary.read_text())['smoke']
        assert all(k in res for k in ('thr', 'val_f1', 'dr', 'fdr', 'f1')), res
        assert all(v == v for v in res.values()), f'NaN in result: {res}'   # NaN != NaN
        print(f'\nSMOKE TEST PASSED in {time.time() - t0:.0f}s  '
              f'(DR {res["dr"]:.1f} / FDR {res["fdr"]:.1f} / F1 {res["f1"]:.1f} -- '
              f'meaningless after 2 epochs; only completion is tested)')
    finally:
        if args.keep:
            print(f'kept {tmp}')
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
