"""Model-free statistics of the candidate graph, as a function of the radius gamma.

    python scripts/candidate_stats.py

Computed on the 54 VALIDATION crops only -- gamma is a design choice, so the test
images are deliberately not used to inform it.

Table 1: per gamma, mean candidates per image, % of GT edges retained as candidates
(the recall ceiling), and the negative:positive ratio the classifier must overcome.

Also: candidates per pore at gamma=5 (how many neighbours each pore's attention
competes over), and mean image intensity of validation vs test (the domain gap).

Bridge analysis: the drop-and-bridge augmentation removes a degree-2 pore B with
neighbours A, C and adds A-C as a positive edge. That label is only usable if A-C is
itself a candidate, i.e. |A-C| <= gamma * d_bar. Reports how often that holds.
"""

import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))

from helper import (build_candidate_edges_gamma_d, load_edges, load_pores, load_split,  # noqa: E402
                    CROP_IMAGE_DIR, CROP_PORE_DIR, CROP_EDGE_DIR)
from PIL import Image  # noqa: E402

GAMMAS = [2, 3, 4, 5, 6, 8]


def main():
    split = load_split()
    ids = split['val_ids']
    rows = {g: [] for g in GAMMAS}
    dbar, gt_len, bridge_ratio, n_pores = [], [], [], []

    for i in ids:
        W, H = Image.open(CROP_IMAGE_DIR / f'{i}.bmp').size
        xy = load_pores(CROP_PORE_DIR / f'{i}.txt')[:, ::-1]          # (y,x) -> (x,y)
        gt = load_edges(CROP_EDGE_DIR / f'{i}.txt')
        gt_set = {tuple(sorted(e)) for e in gt.tolist()}

        for g in GAMMAS:
            cand, d, _ = build_candidate_edges_gamma_d(xy, H, W, gamma=g)
            cand_set = {tuple(e) for e in cand.tolist()}
            kept = len(gt_set & cand_set)
            rows[g].append((len(cand_set), kept, len(gt_set)))
        dbar.append(d)
        n_pores.append(len(xy))

        gt_len.extend(np.linalg.norm(xy[gt[:, 0]] - xy[gt[:, 1]], axis=1))
        nbrs = {}
        for a, b in gt_set:
            nbrs.setdefault(a, []).append(b)
            nbrs.setdefault(b, []).append(a)
        for nb in nbrs.values():
            if len(nb) == 2:                                   # bridgeable degree-2 pore
                bridge_ratio.append(np.linalg.norm(xy[nb[0]] - xy[nb[1]]) / d)

    print(f'{len(ids)} validation crops, mean pore spacing d_bar = {np.mean(dbar):.1f} px\n')
    print(f'{"gamma":>5s} {"cand/img":>9s} {"GT kept %":>10s} {"neg:pos":>8s}')
    for g in GAMMAS:
        c, kept, tot = np.array(rows[g]).sum(axis=0)
        print(f'{g:>5d} {c / len(ids):>9.0f} {100 * kept / tot:>10.2f} {(c - kept) / kept:>8.1f}')

    c5 = np.array(rows[5]).sum(axis=0)
    print(f'\ngamma=5: {2 * c5[0] / sum(n_pores):.1f} candidates per pore, '
          f'{2 * c5[2] / sum(n_pores):.2f} GT edges per pore (mean degree)')

    def mean_intensity(id_list):
        return np.mean([np.asarray(Image.open(CROP_IMAGE_DIR / f'{i}.bmp').convert('L'),
                                   dtype=np.float64).mean() / 255 for i in id_list])
    print(f'mean intensity [0,1]: validation {mean_intensity(ids):.3f}, '
          f'test {mean_intensity(split["test_ids"]):.3f}')

    br = np.array(bridge_ratio)
    print(f'\nGT edge length: mean {np.mean(gt_len):.1f} px')
    print(f'bridge A-C over {len(br)} degree-2 pores: mean {br.mean():.2f} d_bar, '
          f'p95 {np.percentile(br, 95):.2f} d_bar')
    for g in [2, 3, 4, 5]:
        print(f'  bridges inside gamma={g} radius: {100 * (br <= g).mean():.2f}%')


if __name__ == '__main__':
    main()
