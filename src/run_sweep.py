"""Launch the runs declared in configs/sweep.toml, one at a time.

    python src/run_sweep.py                 # all pending runs
    python src/run_sweep.py --dry-run       # print commands, run nothing
    python src/run_sweep.py --only abl_     # substring filter on the run name
    python src/run_sweep.py --list          # table of what is done / pending
    python src/run_sweep.py --force         # retrain even if the checkpoint exists
    python src/run_sweep.py --only base --seeds 0,1   # exactly the report's headline runs

Runs are sequential: each one wants the whole GPU, so overlapping them would just
trade wall-clock for memory pressure.

Completed runs are skipped by checkpoint existence, which makes the sweep resumable
-- interrupting it and re-running picks up where it stopped. That also means a run
killed *midway* leaves no checkpoint and is correctly retried, while a finished run
is never silently repeated.

The manifest owns the filename (runs/{name}_seed{n}.pt, passed as --save-path) rather
than train1.py's suffix builder, so there is exactly one place a run's identity is
decided. train1.py's argparse still owns the defaults; anything the manifest does not
override is whatever train1.py would do on its own.
"""

import argparse
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIG = REPO / 'configs' / 'sweep.toml'
RUNS_DIR = REPO / 'runs'


def load_manifest(path=CONFIG):
    with open(path, 'rb') as f:
        m = tomllib.load(f)
    defaults, runs = m.get('defaults', {}), m.get('runs', [])
    names = [r['name'] for r in runs]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f'duplicate run names in {path}: {sorted(dupes)}')
    return defaults, runs


def to_flags(cfg):
    """Merged config -> CLI flags for train1.py.

    A False boolean emits nothing rather than --flag false: every boolean in
    train1.py is store_true, so 'off' is the absence of the flag. This is what lets
    abl_noimagenet override the default pretrained=true simply by setting it false.
    """
    out = []
    for key, val in cfg.items():
        if isinstance(val, bool):
            if val:
                out.append(f'--{key}')
        else:
            out += [f'--{key}', str(val)]
    return out


def jobs(defaults, runs, only=None, seeds=None):
    for r in runs:
        if only and only not in r['name']:
            continue
        for seed in r.get('seeds', [0]):
            if seeds is not None and seed not in seeds:
                continue
            name = f"{r['name']}_seed{seed}"
            cfg = {**defaults, **r.get('args', {}), 'seed': seed}
            yield name, r, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default=str(CONFIG))
    ap.add_argument('--only', default=None, help='substring filter on run name')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--list', action='store_true', help='show status and exit')
    ap.add_argument('--force', action='store_true', help='retrain finished runs')
    ap.add_argument('--seeds', default=None,
                    help='comma-separated seed filter, e.g. 0,1 (default: all in the manifest)')
    args = ap.parse_args()
    seeds = None if args.seeds is None else {int(x) for x in args.seeds.split(',')}

    os.chdir(REPO)
    RUNS_DIR.mkdir(exist_ok=True)
    defaults, runs = load_manifest(Path(args.config))
    todo = list(jobs(defaults, runs, args.only, seeds))

    if args.list:
        done = sum((RUNS_DIR / f'{n}.pt').exists() for n, _, _ in todo)
        print(f'{len(todo)} runs, {done} done, {len(todo) - done} pending\n')
        for name, r, _ in todo:
            mark = 'done' if (RUNS_DIR / f'{name}.pt').exists() else '  --'
            print(f'  [{mark}] {name:24s} {r["desc"]}')
        return

    pending = [(n, r, c) for n, r, c in todo
               if args.force or not (RUNS_DIR / f'{n}.pt').exists()]
    print(f'{len(todo)} runs in manifest, {len(pending)} to run '
          f'({len(todo) - len(pending)} already done)\n')

    failures, t_start = [], time.time()
    for i, (name, r, cfg) in enumerate(pending, 1):
        ckpt = RUNS_DIR / f'{name}.pt'
        log = RUNS_DIR / f'{name}.log'
        cmd = [sys.executable, 'src/train1.py', *to_flags(cfg), '--save-path', str(ckpt)]

        print(f'[{i}/{len(pending)}] {name}')
        print(f'    {r["desc"]}')
        print(f'    {" ".join(cmd)}')
        if args.dry_run:
            continue

        t0 = time.time()
        with open(log, 'w') as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        if proc.returncode != 0:
            failures.append(name)
            print(f'    FAILED (exit {proc.returncode}) after {mins:.1f} min -- see {log}')
        else:
            print(f'    ok, {mins:.1f} min -> {ckpt.name}')

    if not args.dry_run:
        print(f'\ntotal {(time.time() - t_start) / 60:.1f} min')
        if failures:
            print(f'{len(failures)} failed: {failures}')
            sys.exit(1)


if __name__ == '__main__':
    main()
