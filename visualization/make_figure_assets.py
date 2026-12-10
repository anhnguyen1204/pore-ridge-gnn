"""Render the data panels used by the architecture figure (figures/arch_*.png).

Run from anywhere: `python visualization/make_figure_assets.py`.

Every panel here is a rendering of real data -- a real test crop, its real pores,
its real candidate set, the real backbone feature map, and the real predictions of
a real checkpoint. Nothing is drawn by hand. The architecture diagram
(figures/architecture.drawio) embeds these as base64, so re-running this script and
re-running make_arch_drawio.py is what regenerates the figure.

The previous asset script (make_pipeline_assets.py) was lost, which froze the old
figure's panels as unmodifiable binaries. Keep this one in git.
"""

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))

from helper import (load_pores, load_edges, build_candidate_edges_gamma_d,  # noqa: E402
                    IMG_MEAN, IMG_STD)
from model_loader import load_checkpoint  # noqa: E402

OUT = REPO / 'report' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# --- what to draw -----------------------------------------------------------
SAMPLE_ID = 5             # a test image (ids 1-30)
CKPT      = 'runs/base_seed0.pt'
GAMMA     = 5
K         = 24            # sample points per edge, matches training
CROP      = (95, 60, 150, 150)   # x0, y0, w, h -- region shown in the flow panels
ZOOM_HALF = 26            # half-size of the sampling-callout window

PORE_C = '#00D8F5'        # cyan, matches porekey in the paper
SAMP_C = '#FF1744'        # crimson, matches sampkey
PRED_C = '#00E676'
GT_C   = '#FFD600'

PX = 320                  # panel resolution; keeps base64 small enough for drawio


def _canvas(size_px=PX):
    fig = plt.figure(figsize=(size_px / 100, size_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def _save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=100, pad_inches=0, facecolor='white')
    plt.close(fig)
    print(f'  {name}  {p.stat().st_size / 1024:6.1f} KB')


def main():
    img = np.array(Image.open(f'PoreGroundTruthSampleimage/{SAMPLE_ID}.bmp').convert('L'),
                   dtype=np.float32)
    H, W = img.shape
    pores_yx = load_pores(f'PoreGroundTruthMarked/{SAMPLE_ID}.txt').astype(np.float32)
    pores_xy = np.stack([pores_yx[:, 1], pores_yx[:, 0]], axis=1)
    gt_edges = load_edges(f'PoreGroundTruthEdge/{SAMPLE_ID}.txt')
    N = len(pores_xy)

    cand, d, max_dist = build_candidate_edges_gamma_d(pores_xy, H, W, gamma=GAMMA)
    print(f'image {SAMPLE_ID}: {N} pores, d={d:.2f}px, max_dist={max_dist:.1f}px, '
          f'{len(cand)} candidates, {len(gt_edges)} GT edges')

    x0, y0, cw, ch = CROP
    sub = img[y0:y0 + ch, x0:x0 + cw]
    inside = ((pores_xy[:, 0] >= x0) & (pores_xy[:, 0] < x0 + cw) &
              (pores_xy[:, 1] >= y0) & (pores_xy[:, 1] < y0 + ch))
    loc = pores_xy - np.array([x0, y0], dtype=np.float32)

    def both_in(e):
        return inside[e[:, 0]] & inside[e[:, 1]]

    # ---- 1. input image ----------------------------------------------------
    fig, ax = _canvas()
    ax.imshow(sub, cmap='gray', interpolation='bilinear')
    _save(fig, 'arch_input.png')

    # ---- 2. detected pores -------------------------------------------------
    fig, ax = _canvas()
    ax.imshow(sub, cmap='gray', interpolation='bilinear')
    ax.scatter(loc[inside, 0], loc[inside, 1], s=26, facecolors='none',
               edgecolors=PORE_C, linewidths=1.4)
    ax.set_xlim(0, cw); ax.set_ylim(ch, 0)
    _save(fig, 'arch_pores.png')

    # ---- 3. candidate graph ------------------------------------------------
    # Drawing all ~2.6k in-crop candidates renders as a solid hairball that shows
    # nothing. Two layers instead: the full set as a faint haze (conveys "this is
    # deliberately over-connected", ~35:1 negatives), and one focal pore's ball
    # drawn solid with its gamma*d radius (conveys the actual rule, Eq. 1).
    ci = cand[both_in(cand)]
    focal = np.argmin(np.linalg.norm(loc - np.array([cw / 2, ch / 2]), axis=1)
                      + np.where(inside, 0, 1e6))
    fig, ax = _canvas()
    ax.imshow(sub, cmap='gray', interpolation='bilinear', alpha=0.45)
    for u, v in ci:
        ax.plot([loc[u, 0], loc[v, 0]], [loc[u, 1], loc[v, 1]],
                color='#FF6D00', lw=0.25, alpha=0.13, zorder=2)
    ball = ci[(ci[:, 0] == focal) | (ci[:, 1] == focal)]
    for u, v in ball:
        ax.plot([loc[u, 0], loc[v, 0]], [loc[u, 1], loc[v, 1]],
                color='#FF6D00', lw=1.0, alpha=0.95, zorder=4)
    ax.add_patch(plt.Circle(loc[focal], max_dist, fill=False, color='#FF6D00',
                            lw=1.6, ls=(0, (5, 4)), zorder=5))
    ax.scatter(loc[inside, 0], loc[inside, 1], s=16, color=PORE_C, zorder=6)
    ax.scatter([loc[focal, 0]], [loc[focal, 1]], s=70, color='white',
               edgecolors='#FF6D00', linewidths=2.0, zorder=7)
    ax.set_xlim(0, cw); ax.set_ylim(ch, 0)
    _save(fig, 'arch_candidates.png')
    print(f'  (candidate panel: {len(ci)} in-crop of {len(cand)}, '
          f'focal pore has {len(ball)} in-crop neighbours)')

    # ---- 4. ground-truth ridges -------------------------------------------
    gi = gt_edges[both_in(gt_edges)]
    fig, ax = _canvas()
    ax.imshow(sub, cmap='gray', interpolation='bilinear')
    for u, v in gi:
        ax.plot([loc[u, 0], loc[v, 0]], [loc[u, 1], loc[v, 1]],
                color=GT_C, lw=1.5, zorder=2)
    ax.scatter(loc[inside, 0], loc[inside, 1], s=14, color=PORE_C, zorder=3)
    ax.set_xlim(0, cw); ax.set_ylim(ch, 0)
    _save(fig, 'arch_gt.png')

    # ---- model -------------------------------------------------------------
    model, meta = load_checkpoint(CKPT)
    model.eval()
    print(f'  checkpoint: gamma={meta.get("gamma")} k={meta.get("k")} '
          f'stride={meta.get("feature_stride")} val_f1={meta.get("best_val_f1")}')

    img_t = torch.from_numpy(((img / 255.0) - IMG_MEAN) / IMG_STD).float()[None, None]

    # ---- 5. backbone feature map (all C channels -> RGB via PCA) -----------
    with torch.no_grad():
        fm = model.backbone(img_t)[0]                    # [C, Hf, Wf]
    C, Hf, Wf = fm.shape
    stride = H / Hf
    fy0, fx0 = int(y0 / stride), int(x0 / stride)
    fy1, fx1 = int((y0 + ch) / stride), int((x0 + cw) / stride)
    crop_fm = fm[:, fy0:fy1, fx0:fx1].numpy()

    # A PCA-to-RGB composite reads as rainbow noise. Individual channels in a
    # sequential colormap show what is actually interesting -- the channels are
    # ridge-orientation selective. Drawn as three separate panels so the diagram
    # can stack them into a deck.
    var = crop_fm.reshape(C, -1).var(axis=1)
    for n, c in enumerate(np.argsort(-var)[:3], start=1):
        ch_img = crop_fm[c]
        ch_img = (ch_img - ch_img.min()) / (np.ptp(ch_img) + 1e-8)
        fig, ax = _canvas(220)
        ax.imshow(ch_img, cmap='magma', interpolation='nearest')
        _save(fig, f'arch_fm{n}.png')
    print(f'  feature map {C}x{Hf}x{Wf} (stride {stride:.0f}), '
          f'crop {crop_fm.shape[1]}x{crop_fm.shape[2]}')

    # ---- 6. sampling callout ----------------------------------------------
    # The one panel the old figure got wrong: it showed the k sample points over a
    # bare feature grid, with no ridge underneath, so it could not show the thing
    # that actually matters -- that a true edge's samples stay on one ridge.
    gt_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in gt_edges}
    best = None
    for u, v in gi:
        mid = (loc[u] + loc[v]) / 2
        if ZOOM_HALF < mid[0] < cw - ZOOM_HALF and ZOOM_HALF < mid[1] < ch - ZOOM_HALF:
            L = np.linalg.norm(loc[u] - loc[v])
            if best is None or abs(L - 14) < abs(best[2] - 14):
                best = (u, v, L)
    u, v, L = best
    mid = (loc[u] + loc[v]) / 2
    zx0, zy0 = int(mid[0]) - ZOOM_HALF, int(mid[1]) - ZOOM_HALF
    zoom = sub[zy0:zy0 + 2 * ZOOM_HALF, zx0:zx0 + 2 * ZOOM_HALF]
    betas = np.linspace(0, 1, K)
    pu, pv = loc[u] - [zx0, zy0], loc[v] - [zx0, zy0]
    pts = pu[None, :] * betas[:, None] + pv[None, :] * (1 - betas)[:, None]
    fig, ax = _canvas()
    ax.imshow(zoom, cmap='gray', interpolation='bilinear')
    ax.plot([pu[0], pv[0]], [pu[1], pv[1]], color='white', lw=1.0, alpha=0.5, zorder=2)
    ax.scatter(pts[:, 0], pts[:, 1], s=15, color=SAMP_C, zorder=4,
               edgecolors='white', linewidths=0.5)
    ax.scatter([pu[0], pv[0]], [pu[1], pv[1]], s=95, facecolors='none',
               edgecolors=PORE_C, linewidths=2.4, zorder=5)
    ax.set_xlim(0, 2 * ZOOM_HALF); ax.set_ylim(2 * ZOOM_HALF, 0)
    _save(fig, 'arch_sampling.png')
    print(f'  callout edge len {L:.1f}px, k={K} samples')

    # ---- 7. prediction -----------------------------------------------------
    from helper import load_graph_by_id  # noqa: E402
    data = load_graph_by_id(SAMPLE_ID, gamma=GAMMA, k=meta.get('k', K))
    with torch.no_grad():
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
        logits = model(data)
        prob = torch.sigmoid(logits)
    E = data.edge_index.shape[1] // 2
    prob_und = ((prob[:E] + prob[E:]) / 2).numpy()
    und = data.edge_index[:, :E].numpy().T

    # The checkpoint's own validation-selected threshold (train1.py's best_thr) --
    # the same operating point every number in the report uses.
    thr = float(meta['ckpt']['best_thr'])
    keep = und[prob_und >= thr]
    print(f'  threshold {thr:.3f} -> {len(keep)} predicted edges of {E} candidates')

    ki = keep[both_in(keep)]
    fig, ax = _canvas()
    ax.imshow(sub, cmap='gray', interpolation='bilinear')
    for a, b in ki:
        ax.plot([loc[a, 0], loc[b, 0]], [loc[a, 1], loc[b, 1]],
                color=PRED_C, lw=1.5, zorder=2)
    ax.scatter(loc[inside, 0], loc[inside, 1], s=14, color=PORE_C, zorder=3)
    ax.set_xlim(0, cw); ax.set_ylim(ch, 0)
    _save(fig, 'arch_output.png')

    print('\ndone ->', OUT)


if __name__ == '__main__':
    main()
