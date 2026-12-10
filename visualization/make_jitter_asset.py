"""Render the coordinate-jitter before/after pair (figures/aug_jitter_{before,after}.png).

Run from anywhere: `python visualization/make_jitter_asset.py`.

Companion to make_method_assets.py -- same crop, same vignette size and palette, so the
pair sits next to aug_drop_* / aug_add_* on a slide. The transform is the one in
src/helper.py augment_and_build (lines 394-397): every pore coordinate gets independent
N(0, noise_std^2) noise in x and y (noise_std = 1 px in train1.py), applied to the
pores only -- the image and the GT edge list are untouched, so edges follow the moved
pores. The 1-px sigma is real, not exaggerated; the vignette is ~6x magnified.
"""

import numpy as np
import matplotlib.pyplot as plt

from make_method_assets import (REPO, OUT, AUG_STEM, AUG_WIN, VIGNETTE, SEED,   # noqa: F401
                                PORE_C, GT_C, NEW_C, _canvas, _save)
from helper import load_source, crop_source_graph, CROP_W, CROP_H

NOISE_STD = 1.0     # train1.py: noise_std = 1.0
WIN_CENTRE = (88.0, 86.0)   # vignette centre in crop coords; chosen for many pores in view


def main():
    img, pores_yx, edges = load_source(AUG_STEM)
    x0, y0 = AUG_WIN
    crop, p_yx, e = crop_source_graph(img, pores_yx, edges,
                                      x0 + (CROP_W - 1) / 2.0, y0 + (CROP_H - 1) / 2.0, 0.0)
    xy = np.stack([p_yx[:, 1], p_yx[:, 0]], axis=1).astype(np.float32)
    H, W = crop.shape

    rng = np.random.default_rng(SEED)
    xy_j = xy + rng.normal(0, NOISE_STD, size=xy.shape).astype(np.float32)
    xy_j[:, 0] = np.clip(xy_j[:, 0], 0, W - 1)
    xy_j[:, 1] = np.clip(xy_j[:, 1], 0, H - 1)

    cx = float(np.clip(WIN_CENTRE[0], VIGNETTE, W - VIGNETTE))
    cy = float(np.clip(WIN_CENTRE[1], VIGNETTE, H - VIGNETTE))
    off = np.array([cx - VIGNETTE, cy - VIGNETTE])
    inside = ((xy[:, 0] > off[0]) & (xy[:, 0] < off[0] + 2 * VIGNETTE) &
              (xy[:, 1] > off[1]) & (xy[:, 1] < off[1] + 2 * VIGNETTE))

    def vignette():
        fig, ax = _canvas()
        ax.imshow(crop[int(off[1]):int(off[1]) + 2 * VIGNETTE,
                       int(off[0]):int(off[0]) + 2 * VIGNETTE],
                  cmap='gray', interpolation='bilinear', vmin=0, vmax=255)
        ax.set_xlim(0, 2 * VIGNETTE)
        ax.set_ylim(2 * VIGNETTE, 0)
        return fig, ax

    def graph(ax, pts, pore_color, edge_color):
        q = pts - off
        for u, v in e:
            ax.plot([q[u, 0], q[v, 0]], [q[u, 1], q[v, 1]], color=edge_color, lw=1.6,
                    alpha=0.9, zorder=2, solid_capstyle='round')
        ax.scatter(q[inside, 0], q[inside, 1], s=68, color=pore_color, zorder=4,
                   edgecolors='#00343d' if pore_color == PORE_C else '#4a0057',
                   linewidths=0.8)

    fig, ax = vignette()
    graph(ax, xy, PORE_C, GT_C)
    _save(fig, 'aug_jitter_before.png')

    fig, ax = vignette()
    # ghost of where each pore was, with a short tether to where it landed
    q0, q1 = xy - off, xy_j - off
    for i in np.where(inside)[0]:
        ax.plot([q0[i, 0], q1[i, 0]], [q0[i, 1], q1[i, 1]], color='white', lw=1.4,
                alpha=0.9, zorder=3)
    ax.scatter(q0[inside, 0], q0[inside, 1], s=68, facecolors='none', edgecolors='white',
               linewidths=1.2, zorder=3, ls=(0, (2, 1.5)))
    graph(ax, xy_j, NEW_C, NEW_C)
    _save(fig, 'aug_jitter_after.png')

    d = np.linalg.norm(xy_j - xy, axis=1)[inside]
    print(f'  [jitter] {inside.sum()} pores in view, sigma={NOISE_STD}px, '
          f'mean shift {d.mean():.2f}px, max {d.max():.2f}px')


if __name__ == '__main__':
    main()
