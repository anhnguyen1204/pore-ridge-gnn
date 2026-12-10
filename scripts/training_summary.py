"""Per-checkpoint training summary from the histories stored in each checkpoint.

    python scripts/training_summary.py                  # every runs/*.pt

Prints the config tag, best epoch (by validation F1), best validation F1, and the
final/minimum training loss. Used in the report's failure analysis to separate an
optimisation failure (training loss never drops) from overfitting or a capacity
effect (training loss drops, validation does not follow).
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs/*.pt')
    args = ap.parse_args()

    print(f'{"checkpoint":24s} {"seed":>4s} {"ep":>4s} {"best_ep":>7s} {"best_valF1":>10s} '
          f'{"train_final":>11s} {"train_min":>9s} {"gpu":>s}')
    for path in sorted(glob.glob(args.runs)):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        tl = np.array(ck['train_loss_history'])
        print(f'{Path(path).stem:24s} {ck.get("seed", -1):>4d} {len(tl):>4d} '
              f'{ck["best_epoch"]:>7d} {ck["best_val_f1"]:>10.4f} {tl[-1]:>11.4f} '
              f'{tl.min():>9.4f} {ck.get("gpu_name") or "not recorded"}')


if __name__ == '__main__':
    main()
