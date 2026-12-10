"""Render the standalone Method-section panels (figures/cand_*.png, figures/aug_*.png).

Run from anywhere: `python visualization/make_method_assets.py`.

Companion to make_figure_assets.py, which renders the panels *embedded inside* the
architecture diagram. This one renders the panels that stand on their own as
LaTeX figures:

  cand_rule.png / cand_gt.png      -- Section 3.2, candidate graph construction
  aug_source.png                   -- Section 3.7, online tilted source cropping
  aug_tilted_crop.png              -- ditto, our crop
  aug_rotated_crop.png             -- ditto, the rotate-an-already-cut-crop alternative
  aug_drop_{before,after}.png      -- Section 3.7, drop + bridge
  aug_add_{before,after}.png       -- Section 3.7, add by edge split

Everything is real data: real sources, real pores, real GT edges, and the real
transforms from src/helper.py. The two topology augmentations are re-implemented
here only because augment_and_build() returns a finished graph and does not expose
*which* pore it dropped or split; the formulas mirror helper.py lines 399-470 and
the assertions below check they still agree with it.
"""

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Match the paper's body font. wacv.sty does \RequirePackage{times}, which this TeX
# installation resolves to URW Nimbus Roman (the build embeds utmr8a.pfb) -- so
# Nimbus Roman here is the same typeface, not a lookalike. STIX is the Times-metric
# math set, for the gamma/d-bar label. Without this, panel text renders in
# matplotlib's default DejaVu Sans and visibly clashes with the surrounding page.
matplotlib.rcParams['font.family'] = 'serif'
matplotlib.rcParams['font.serif'] = ['Nimbus Roman', 'Times New Roman',
                                     'Liberation Serif', 'DejaVu Serif']
matplotlib.rcParams['mathtext.fontset'] = 'stix'
from matplotlib.patches import Polygon, Rectangle, FancyArrowPatch
from PIL import Image
from scipy.ndimage import affine_transform as scipy_affine

REPO = Path(__file__).resolve().parent.parent
os.chdir(REPO)
sys.path.insert(0, str(REPO / 'src'))

from helper import (load_pores, load_edges, load_source, crop_source_graph,   # noqa: E402
                    build_candidate_edges_gamma_d, CROP_W, CROP_H)

OUT = REPO / 'report' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

# --- what to draw -----------------------------------------------------------
CAND_ID    = 5              # test image used for the candidate-rule panels
CAND_WIN   = 200            # side of the window, px. Must comfortably exceed
                            # 2*gamma*d (=141px here) or the focal pore's radius
                            # runs off the panel and the rule becomes invisible.
GAMMA      = 5

SRC_STEM   = '13_2_5'       # a training source (fingerprint_tracing_split.json)
TILT_DEG   = 45.0           # worst-case tilt: AABB 396px, the tightest fit in 480
DEMO_ANGLES = (0.0, 22.0, TILT_DEG)

AUG_STEM   = '13_2_5'       # source the topology-aug vignettes are cut from
AUG_WIN    = (150, 110)     # x0, y0 of the axis-aligned window used for them
VIGNETTE   = 34             # half-height of the drop/add zoom window, px. Sized so
                            # the A-B-C triple (~2 d, i.e. ~27px) spans a good
                            # fraction of the panel; wider and it is lost in context.
SEED       = 0

# palette, shared with make_figure_assets.py
PORE_C = '#00D8F5'          # cyan   -- pores
GT_C   = '#00C853'          # green  -- ground-truth ridge edges
CAND_C = '#FF6D00'          # orange -- candidate edges
NEW_C  = '#E040FB'          # magenta-- edges/pores the augmentation created
LOST_C = '#FF1744'          # crimson-- pores the alternative crop discards

PX = 420


def _canvas(w_px=PX, h_px=None):
    h_px = w_px if h_px is None else h_px
    fig = plt.figure(figsize=(w_px / 100, h_px / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def _save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=200, pad_inches=0, facecolor='white')
    plt.close(fig)
    print(f'  {name:26s} {p.stat().st_size / 1024:6.1f} KB')


def _draw_edges(ax, xy, edges, color, lw, alpha=1.0, z=2, ls='-'):
    for u, v in edges:
        ax.plot([xy[u, 0], xy[v, 0]], [xy[u, 1], xy[v, 1]],
                color=color, lw=lw, alpha=alpha, zorder=z, ls=ls,
                solid_capstyle='round')


# ─────────────────────────────────────────────────────────────────────────────
# Section 3.2 -- candidate graph construction
# ─────────────────────────────────────────────────────────────────────────────

def candidate_panels():
    """E (over-connected) beside E* (true), for one focal pore.

    Drawing the *whole* window's candidate set reproduces the architecture figure's
    orange haze and says nothing quantitative. Drawing one pore's ball instead lets
    the reader count it: 27 candidates, 2 of them true. That single pore is what the
    ~35:1 imbalance looks like locally, and the dashed circle is Equation 1 itself.
    """
    img = np.array(Image.open(f'PoreGroundTruthSampleimage/{CAND_ID}.bmp').convert('L'),
                   dtype=np.float32)
    H, W = img.shape
    pores_yx = load_pores(f'PoreGroundTruthMarked/{CAND_ID}.txt').astype(np.float32)
    pores_xy = np.stack([pores_yx[:, 1], pores_yx[:, 0]], axis=1)
    gt = load_edges(f'PoreGroundTruthEdge/{CAND_ID}.txt')

    cand, d, max_dist = build_candidate_edges_gamma_d(pores_xy, H, W, gamma=GAMMA)
    assert CAND_WIN > 2 * max_dist, 'window too small to show the gamma*d radius'

    # Focal pore first, window second: the pore has to sit at the centre or its ball
    # is clipped. Prefer a degree-2 pore (the common case) far from the image border.
    deg = np.zeros(len(pores_xy), int)
    for i, j in gt:
        deg[i] += 1
        deg[j] += 1
    half = CAND_WIN / 2
    ok = ((pores_xy[:, 0] >= half) & (pores_xy[:, 0] <= W - half) &
          (pores_xy[:, 1] >= half) & (pores_xy[:, 1] <= H - half) & (deg == 2))
    assert ok.any(), 'no interior degree-2 pore to centre the window on'
    centre_img = np.array([W / 2, H / 2])
    focal = int(np.argmin(np.linalg.norm(pores_xy - centre_img, axis=1)
                          + np.where(ok, 0, 1e6)))

    x0 = int(round(pores_xy[focal, 0] - half))
    y0 = int(round(pores_xy[focal, 1] - half))
    sub = img[y0:y0 + CAND_WIN, x0:x0 + CAND_WIN]
    inside = ((pores_xy[:, 0] >= x0) & (pores_xy[:, 0] < x0 + CAND_WIN) &
              (pores_xy[:, 1] >= y0) & (pores_xy[:, 1] < y0 + CAND_WIN))
    loc = pores_xy - np.array([x0, y0], dtype=np.float32)

    def both_in(e):
        return inside[e[:, 0]] & inside[e[:, 1]]

    gi = gt[both_in(gt)]
    ball = cand[(cand[:, 0] == focal) | (cand[:, 1] == focal)]
    true_ball = gt[(gt[:, 0] == focal) | (gt[:, 1] == focal)]

    def base(ax):
        ax.imshow(sub, cmap='gray', interpolation='bilinear')
        ax.set_xlim(0, CAND_WIN)
        ax.set_ylim(CAND_WIN, 0)
        ax.scatter(loc[inside, 0], loc[inside, 1], s=34, color=PORE_C, zorder=6,
                   edgecolors='#00343d', linewidths=0.7)

    def focal_marker(ax):
        ax.scatter([loc[focal, 0]], [loc[focal, 1]], s=170, color='white',
                   edgecolors=CAND_C, linewidths=2.8, zorder=8)

    # (a) the rule: every pore inside the radius is a candidate
    fig, ax = _canvas()
    base(ax)
    ax.add_patch(plt.Circle(loc[focal], max_dist, fc='#000000', alpha=0.22,
                            ec='none', zorder=1))
    _draw_edges(ax, loc, ball, CAND_C, 1.9, alpha=0.95, z=4)
    ax.add_patch(plt.Circle(loc[focal], max_dist, fill=False, color=CAND_C,
                            lw=2.4, ls=(0, (7, 4)), zorder=5))
    focal_marker(ax)
    # radius arrow, drawn up-left where this window's ball happens to be sparsest
    tip = loc[focal] + np.array([-max_dist * 0.707, -max_dist * 0.707])
    ax.annotate('', xy=tip, xytext=loc[focal], zorder=9,
                arrowprops=dict(arrowstyle='-|>', color='white', lw=2.2,
                                shrinkA=0, shrinkB=0, mutation_scale=15))
    lab = loc[focal] + np.array([-max_dist * 0.36, -max_dist * 0.40])
    ax.text(lab[0], lab[1], r'$\gamma\bar{d}$', color='white', fontsize=19,
            ha='center', va='center', zorder=10,
            bbox=dict(boxstyle='round,pad=0.18', fc='#000000CC', ec='none'))
    _save(fig, 'cand_rule.png')

    # (b) the labels: of that same ball, only two candidates are positive. Drawing
    # the ball again underneath is what makes the ratio legible -- the reader sees
    # the two survivors against the 77 they were picked out of, not just a tidy
    # ridge graph.
    fig, ax = _canvas()
    base(ax)
    _draw_edges(ax, loc, ball, CAND_C, 1.0, alpha=0.30, z=2)
    _draw_edges(ax, loc, gi, GT_C, 1.3, alpha=0.35, z=3)
    _draw_edges(ax, loc, true_ball, 'white', 5.0, alpha=1.0, z=4)
    _draw_edges(ax, loc, true_ball, GT_C, 3.0, alpha=1.0, z=5)
    # A true edge is ~1 d long and the radius is 5 d, so the two positives are stubs
    # at this scale -- which is exactly the point, but it needs a marker to be found.
    nbr = sorted({int(v) for e in true_ball for v in e} - {focal})
    ax.scatter(loc[nbr, 0], loc[nbr, 1], s=150, facecolors='none',
               edgecolors=GT_C, linewidths=2.8, zorder=7)
    ax.add_patch(plt.Circle(loc[focal], max_dist, fill=False, color=CAND_C,
                            lw=2.0, ls=(0, (7, 4)), alpha=0.5, zorder=1))
    focal_marker(ax)
    _save(fig, 'cand_gt.png')

    print(f'  [cand] image {CAND_ID}: N={len(pores_xy)} pores, d={d:.2f}px, '
          f'gamma*d={max_dist:.1f}px, {len(cand)} candidates, {len(gt)} GT')
    print(f'  [cand] window {CAND_WIN}x{CAND_WIN}px at ({x0},{y0}): '
          f'{int(inside.sum())} pores, {len(gi)} GT edges')
    print(f'  [cand] focal pore #{focal}: {len(ball)} candidates, '
          f'{len(true_ball)} of them true')
    return dict(N=len(pores_xy), n_cand=len(cand), n_gt=len(gt),
                focal_cand=len(ball), focal_true=len(true_ball),
                d=d, max_dist=max_dist)


# ─────────────────────────────────────────────────────────────────────────────
# Section 3.7 -- online tilted source cropping
# ─────────────────────────────────────────────────────────────────────────────

def _window_corners(cx, cy, angle_deg, w=CROP_W, h=CROP_H):
    """Corners of a tilted crop window, in source pixels.

    Exactly the crop-local -> source map that crop_source_graph applies to pixels:
        x_src = cx + ca*(u-ou) - sa*(v-ov)
        y_src = cy + sa*(u-ou) + ca*(v-ov)
    evaluated at the four (u, v) corners.
    """
    ou, ov = (w - 1) / 2.0, (h - 1) / 2.0
    rad = np.deg2rad(angle_deg)
    ca, sa = np.cos(rad), np.sin(rad)
    out = []
    for u, v in [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]:
        out.append([cx + ca * (u - ou) - sa * (v - ov),
                    cy + sa * (u - ou) + ca * (v - ov)])
    return np.array(out)


def _clamp_centre(cx, cy, angle_deg, src_w, src_h, w=CROP_W, h=CROP_H):
    """Nearest window centre that keeps the tilted window fully inside the source.

    The same anchor-then-clamp rule sample_crop_window() uses: the valid range for
    the centre shrinks as the tilt grows, because the window's axis-aligned bounding
    box grows with it.
    """
    rad = np.deg2rad(angle_deg)
    ca, sa = abs(np.cos(rad)), abs(np.sin(rad))
    bw, bh = w * ca + h * sa, w * sa + h * ca

    def snap(val, lo, hi):
        """Nearest half-integer centre inside [lo, hi].

        A 320-wide window centred at x.5 starts at an *integer* offset, which is the
        pixel-exact no-interpolation case (crop_source_graph's fast path). Keeping
        the centres on that grid matters for the crop comparison below: it makes the
        axis-aligned crop an exact slice of the source, so rotating it resamples
        once, exactly like the tilted crop does, and the two stay comparable.
        """
        v = np.floor(np.clip(val, lo, hi)) + 0.5
        if v < lo:
            v += 1.0
        if v > hi:
            v -= 1.0
        return float(v)

    return (snap(cx, bw / 2, (src_w - 1) - bw / 2),
            snap(cy, bh / 2, (src_h - 1) - bh / 2))


def source_panel():
    """The 640x480 source with three sampled windows, incl. the worst-case tilt."""
    img, pores_yx, edges = load_source(SRC_STEM)
    src_h, src_w = img.shape

    # Three placements, spread out rather than drawn at random so the panel reads as
    # "the window lands anywhere, at any angle" without the overlap swallowing the
    # geometry. Each is clamped exactly as the sampler clamps. The 45-degree one is
    # the worst case for the fit argument and is the window panel (b) shows.
    targets = [(180, 120), (470, 300), (290, 240)]
    centres = [_clamp_centre(cx, cy, ang, src_w, src_h)
               for (cx, cy), ang in zip(targets, DEMO_ANGLES)]

    fig, ax = _canvas(int(src_w * 0.72), int(src_h * 0.72))
    ax.imshow(img, cmap='gray', interpolation='bilinear')
    ax.set_xlim(0, src_w)
    ax.set_ylim(src_h, 0)

    for k, ((cx, cy), ang) in enumerate(zip(centres, DEMO_ANGLES)):
        c = _window_corners(cx, cy, ang)
        assert (c[:, 0] >= -0.5).all() and (c[:, 0] <= src_w - 0.5).all(), 'window off source'
        assert (c[:, 1] >= -0.5).all() and (c[:, 1] <= src_h - 0.5).all(), 'window off source'
        main = (ang == TILT_DEG)
        ax.add_patch(Polygon(c, closed=True, fill=False, ec=NEW_C,
                             lw=3.2 if main else 1.6,
                             alpha=1.0 if main else 0.55, zorder=4))
        if main:
            ax.add_patch(Polygon(c, closed=True, fc=NEW_C, alpha=0.13, ec='none', zorder=3))

    # Worst-case fit argument, on the 45-degree window: its bounding box is the
    # largest any tilt produces, and it still clears the source's 480px short side.
    cx, cy = centres[-1]
    c = _window_corners(cx, cy, TILT_DEG)
    bx0, bx1 = c[:, 0].min(), c[:, 0].max()
    by0, by1 = c[:, 1].min(), c[:, 1].max()
    diag = float(np.hypot(CROP_W - 1, CROP_H - 1))

    # Each white annotation goes over a dark casing, so it survives both the pale
    # paper on the left of the source and the inked ridges on the right.
    for w, col, z, a in ((3.6, 'black', 5, 0.45), (1.8, 'white', 6, 1.0)):
        ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False,
                               ec=col, lw=w, ls=(0, (5, 4)), alpha=a, zorder=z))
        ax.plot([c[0, 0], c[2, 0]], [c[0, 1], c[2, 1]], color=col, lw=w * 0.8,
                ls=(0, (2, 3)), alpha=a, zorder=z)

    def vspan(x, y_lo, y_hi, text, ha, tx):
        ax.add_patch(FancyArrowPatch((x, y_lo), (x, y_hi), arrowstyle='<|-|>',
                                     color='white', lw=1.8, mutation_scale=13,
                                     zorder=7))
        ax.text(tx, (y_lo + y_hi) / 2, text, color='white', fontsize=15,
                ha=ha, va='center', rotation=90, zorder=8,
                bbox=dict(boxstyle='round,pad=0.18', fc='#000000AA', ec='none'))

    vspan(bx0 + 13, by0, by1, f'{by1 - by0:.0f} px', 'left', bx0 + 21)
    vspan(src_w - 22, 4, src_h - 4, f'{src_h} px', 'right', src_w - 30)

    print(f'  [src] {SRC_STEM}: {src_w}x{src_h}, {len(pores_yx)} pores, '
          f'{len(edges)} GT edges; 45deg AABB {bx1 - bx0:.0f}x{by1 - by0:.0f}px, '
          f'diagonal {diag:.0f}px')
    _save(fig, 'aug_source.png')
    return centres[-1], diag


def crop_comparison(centre):
    """Tilted source crop vs. rotating an already-cut crop, at the same centre/angle.

    Both panels show the same underlying disc of the source; they can only differ
    outside the inscribed circle, where one has real ridges and the other has
    padding. The assertion below pins that down numerically instead of taking it on
    faith from the pictures.
    """
    img, pores_yx, edges = load_source(AUG_STEM)
    cx, cy = centre

    # ours: tilt the window, cut from the source
    tilt_img, tilt_p, tilt_e = crop_source_graph(img, pores_yx, edges, cx, cy, TILT_DEG)

    # alternative: cut axis-aligned first, then rotate the finished crop
    flat_img, flat_p, flat_e = crop_source_graph(img, pores_yx, edges, cx, cy, 0.0)
    rad = np.deg2rad(TILT_DEG)
    ca, sa = np.cos(rad), np.sin(rad)
    ou, ov = (CROP_W - 1) / 2.0, (CROP_H - 1) / 2.0
    pad = float(flat_img.mean())          # flat mean-grey, what a border fill gives
    rot_img = scipy_affine(flat_img, np.array([[ca, sa], [-sa, ca]]),
                           offset=np.array([ov - sa * ou - ca * ov,
                                            ou - ca * ou + sa * ov]),
                           output_shape=(CROP_H, CROP_W), order=1,
                           mode='constant', cval=pad)
    # A pore at flat-crop (v,u) lands at the inverse of the pixel map above.
    du, dv = flat_p[:, 1] - ou, flat_p[:, 0] - ov
    rot_p = np.stack([-sa * du + ca * dv + ov,      # v (row)
                      ca * du + sa * dv + ou],      # u (col)
                     axis=1)
    keep = ((rot_p[:, 1] >= 0) & (rot_p[:, 1] <= CROP_W - 1) &
            (rot_p[:, 0] >= 0) & (rot_p[:, 0] <= CROP_H - 1))
    lost = int((~keep).sum())

    # Two checks that the comparison really is like-for-like, because the whole point
    # of the panel pair is that only the corners differ. Neither is visible in the
    # rendered figure, so nothing else would catch a sign slip in the maps above.
    vv, uu = np.mgrid[0:CROP_H, 0:CROP_W]
    disc = ((uu - ou) ** 2 + (vv - ov) ** 2) <= (min(ou, ov) * 0.95) ** 2
    dev = float(np.abs(tilt_img[disc] - rot_img[disc]).max())
    assert dev < 2.0, f'the two crops should share their centre disc, got {dev:.1f}'
    print(f'  [crop] centre-disc agreement: max |difference| {dev:.3f} grey levels')
    # every pore the rotation keeps must coincide with one the tilted crop kept
    if int(keep.sum()):
        dmax = float(np.linalg.norm(rot_p[keep][:, None, :] - tilt_p[None, :, :],
                                    axis=2).min(axis=1).max())
        assert dmax < 0.01, f'pore maps disagree by {dmax:.3f}px'

    # Where the rotation had nothing to read from. Derived by pushing an all-ones
    # image through the identical transform rather than by testing rot_img against
    # the fill value, which would also flag any real pixel that happens to equal it.
    pad_mask = scipy_affine(np.ones_like(flat_img), np.array([[ca, sa], [-sa, ca]]),
                            offset=np.array([ov - sa * ou - ca * ov,
                                             ou - ca * ou + sa * ov]),
                            output_shape=(CROP_H, CROP_W), order=1,
                            mode='constant', cval=0.0) < 0.999

    def draw(ax, im, p, e):
        ax.imshow(im, cmap='gray', interpolation='bilinear', vmin=0, vmax=255)
        # Markers stay small: ~450 pores on a 320x240 panel that prints 1.6in wide,
        # so anything larger merges into one cyan mass and hides the ridges the
        # panel exists to show.
        _draw_edges(ax, np.stack([p[:, 1], p[:, 0]], 1), e, GT_C, 0.55, alpha=0.9, z=3)
        ax.scatter(p[:, 1], p[:, 0], s=5.5, color=PORE_C, zorder=4, linewidths=0)
        ax.set_xlim(-0.5, CROP_W - 0.5)
        ax.set_ylim(CROP_H - 0.5, -0.5)

    fig, ax = _canvas(CROP_W, CROP_H)
    draw(ax, tilt_img, tilt_p, tilt_e)
    _save(fig, 'aug_tilted_crop.png')

    fig, ax = _canvas(CROP_W, CROP_H)
    kp = rot_p[keep]
    old_to_new = np.full(len(rot_p), -1, np.int64)
    old_to_new[keep] = np.arange(int(keep.sum()))
    ke = old_to_new[flat_e[keep[flat_e[:, 0]] & keep[flat_e[:, 1]]]] if len(flat_e) else flat_e
    draw(ax, rot_img, kp, ke)
    # Tint the padded wedges. They are already visible as flat grey at full size, but
    # this panel prints small and the whole comparison turns on them being noticed.
    tint = np.zeros((CROP_H, CROP_W, 4), np.float32)
    tint[pad_mask] = (1.0, 0.09, 0.27, 0.30)
    ax.imshow(tint, interpolation='nearest', zorder=5)
    _save(fig, 'aug_rotated_crop.png')

    print(f'  [crop] tilted source crop: {len(tilt_p)} pores, {len(tilt_e)} edges, '
          'no padding')
    print(f'  [crop] rotate-then-crop:   {int(keep.sum())} pores '
          f'({lost} lost, {100 * lost / max(len(flat_p), 1):.1f}%), '
          f'{100 * float((rot_img == pad).mean()):.1f}% padded pixels')
    return dict(n_tilt=len(tilt_p), n_flat=len(flat_p), lost=lost,
                lost_pct=100 * lost / max(len(flat_p), 1),
                pad_pct=100 * float((rot_img == pad).mean()))


# ─────────────────────────────────────────────────────────────────────────────
# Section 3.7 -- topology-aware pore augmentation
# ─────────────────────────────────────────────────────────────────────────────

def pore_aug_panels():
    """drop+bridge and add-by-split, each as a before/after pair on one real crop.

    The two transforms mirror helper.py's augment_and_build (lines 399-470); the
    add-by-split jitter uses the same t ~ U(0.35,0.65) along the chord and
    ~U(-0.1,0.1)*d_spacing perpendicular offset.
    """
    img, pores_yx, edges = load_source(AUG_STEM)
    x0, y0 = AUG_WIN
    crop, p_yx, e = crop_source_graph(img, pores_yx, edges,
                                      x0 + (CROP_W - 1) / 2.0, y0 + (CROP_H - 1) / 2.0,
                                      0.0)
    xy = np.stack([p_yx[:, 1], p_yx[:, 0]], axis=1)
    H, W = crop.shape

    nbrs = [[] for _ in range(len(xy))]
    for i, j in e:
        nbrs[int(i)].append(int(j))
        nbrs[int(j)].append(int(i))
    deg = np.array([len(n) for n in nbrs])

    def window(centre):
        cx, cy = centre
        cx = float(np.clip(cx, VIGNETTE, W - VIGNETTE))
        cy = float(np.clip(cy, VIGNETTE, H - VIGNETTE))
        return cx - VIGNETTE, cy - VIGNETTE

    def vignette(wx, wy):
        fig, ax = _canvas()
        ax.imshow(crop[int(wy):int(wy) + 2 * VIGNETTE, int(wx):int(wx) + 2 * VIGNETTE],
                  cmap='gray', interpolation='bilinear', vmin=0, vmax=255)
        ax.set_xlim(0, 2 * VIGNETTE)
        ax.set_ylim(2 * VIGNETTE, 0)
        return fig, ax

    def context(ax, off, keep=None, hide=()):
        """Faint surrounding graph, so the vignette reads as a fingerprint, not a sketch."""
        vis = np.ones(len(xy), bool) if keep is None else keep
        for u, v in e:
            if u in hide or v in hide or not (vis[u] and vis[v]):
                continue
            ax.plot([xy[u, 0] - off[0], xy[v, 0] - off[0]],
                    [xy[u, 1] - off[1], xy[v, 1] - off[1]],
                    color=GT_C, lw=1.6, alpha=0.85, zorder=2, solid_capstyle='round')
        sel = vis.copy()
        for h in hide:
            sel[h] = False
        ax.scatter(xy[sel, 0] - off[0], xy[sel, 1] - off[1], s=68, color=PORE_C,
                   zorder=4, edgecolors='#00343d', linewidths=0.8)

    def tag(ax, pos, text, color, perp):
        """Label a pore, offset *perpendicular* to the chain it sits on.

        A, B and C are collinear along a ridge by construction, so an offset along
        the usual `slightly above` direction stacks all three labels on top of one
        another and on top of the markers they name.
        """
        ax.text(pos[0] + perp[0] * 4.5, pos[1] + perp[1] * 4.5, text, color=color,
                fontsize=13, fontweight='bold', ha='center', va='center', zorder=9,
                bbox=dict(boxstyle='round,pad=0.14', fc='#000000C0', ec='none'))

    def perp_of(p, q):
        v = np.asarray(q, float) - np.asarray(p, float)
        n = np.linalg.norm(v) + 1e-9
        return np.array([-v[1] / n, v[0] / n])

    # ---- drop + bridge -----------------------------------------------------
    # Pick a degree-2 pore whose neighbours both sit well inside the vignette, and
    # whose A-B-C chain has a *moderate* bend. The extremes both mislead: a perfectly
    # straight chain hides the bridge underneath the two edges it replaces, and the
    # most-kinked chain in the crop makes the bridge look like it ignores the ridge.
    # BEND_TARGET ~= 157 degrees, near the median for a real ridge chain.
    BEND_TARGET = 0.08
    best = None
    for b in np.where(deg == 2)[0]:
        a, c = nbrs[b]
        pts = xy[[a, b, c]]
        if not (VIGNETTE < pts[:, 0].min() and pts[:, 0].max() < W - VIGNETTE and
                VIGNETTE < pts[:, 1].min() and pts[:, 1].max() < H - VIGNETTE):
            continue
        if max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) > 1.4 * VIGNETTE:
            continue
        v1, v2 = xy[a] - xy[b], xy[c] - xy[b]
        cosang = (v1 @ v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        bend = abs(cosang + 1.0)                       # 0 == perfectly straight
        score = abs(bend - BEND_TARGET)
        if best is None or score < best[0]:
            best = (score, int(a), int(b), int(c))
    assert best is not None, 'no usable degree-2 pore in this crop'
    _, a, b, c = best
    off = window(xy[b])
    pd = perp_of(xy[a], xy[c])

    fig, ax = vignette(*off)
    context(ax, off)
    # highlight the chain about to be modified, so the reader knows where to look
    _draw_edges(ax, xy - np.asarray(off), np.array([[a, b], [b, c]]), 'white',
                4.6, alpha=0.9, z=4)
    _draw_edges(ax, xy - np.asarray(off), np.array([[a, b], [b, c]]), GT_C,
                3.0, alpha=1.0, z=5)
    ax.scatter([xy[b, 0] - off[0]], [xy[b, 1] - off[1]], s=230, facecolors='none',
               edgecolors=LOST_C, linewidths=2.8, zorder=6)
    for nm, idx in (('A', a), ('B', b), ('C', c)):
        tag(ax, xy[idx] - off, nm, 'white', pd)
    _save(fig, 'aug_drop_before.png')

    fig, ax = vignette(*off)
    context(ax, off, hide={b})
    ax.plot([xy[a, 0] - off[0], xy[c, 0] - off[0]],
            [xy[a, 1] - off[1], xy[c, 1] - off[1]],
            color=NEW_C, lw=3.0, zorder=5, solid_capstyle='round')
    ax.scatter([xy[b, 0] - off[0]], [xy[b, 1] - off[1]], s=230, facecolors='none',
               edgecolors=LOST_C, linewidths=2.2, zorder=6, ls=(0, (3, 2)))
    for nm, idx in (('A', a), ('C', c)):
        tag(ax, xy[idx] - off, nm, 'white', pd)
    _save(fig, 'aug_drop_after.png')

    # ---- add by edge split -------------------------------------------------
    rng = np.random.default_rng(SEED)
    d_spacing = float(np.sqrt((H * W) / max(len(xy), 1)))
    cands = [(int(u), int(v)) for u, v in e
             if VIGNETTE < min(xy[u, 0], xy[v, 0]) and max(xy[u, 0], xy[v, 0]) < W - VIGNETTE
             and VIGNETTE < min(xy[u, 1], xy[v, 1]) and max(xy[u, 1], xy[v, 1]) < H - VIGNETTE]
    # the longest such edge: the inserted pore is then unambiguously mid-ridge
    a2, c2 = max(cands, key=lambda uv: np.linalg.norm(xy[uv[0]] - xy[uv[1]]))
    A, C = xy[a2], xy[c2]
    d_vec = C - A
    L = float(np.linalg.norm(d_vec))
    u_par = d_vec / L
    u_perp = np.array([-u_par[1], u_par[0]], np.float32)
    t = 0.5 + float(rng.uniform(-0.15, 0.15))
    perp = float(rng.uniform(-0.1, 0.1)) * d_spacing
    B = A + t * d_vec + perp * u_perp
    off2 = window((A + C) / 2)
    pd2 = perp_of(A, C)

    fig, ax = vignette(*off2)
    context(ax, off2)
    for col, w, z in (('white', 4.6, 4), (GT_C, 3.0, 5)):
        ax.plot([A[0] - off2[0], C[0] - off2[0]], [A[1] - off2[1], C[1] - off2[1]],
                color=col, lw=w, zorder=z, solid_capstyle='round')
    for nm, pt in (('A', A), ('C', C)):
        tag(ax, pt - off2, nm, 'white', pd2)
    _save(fig, 'aug_add_before.png')

    fig, ax = vignette(*off2)
    context(ax, off2)
    for P in (A, C):
        ax.plot([P[0] - off2[0], B[0] - off2[0]], [P[1] - off2[1], B[1] - off2[1]],
                color=NEW_C, lw=3.0, zorder=5, solid_capstyle='round')
    # No dashed A-C chord here. The jitter is deliberately sub-pixel to ~1px, so the
    # chord would sit invisibly under the magenta pair, and drawing it thick enough
    # to see would overstate how far off-centre the split actually lands.
    ax.scatter([B[0] - off2[0]], [B[1] - off2[1]], s=120, color=NEW_C, zorder=7,
               edgecolors='white', linewidths=1.8)
    for nm, pt in (('A', A), ('B', B), ('C', C)):
        tag(ax, pt - off2, nm, 'white' if nm != 'B' else NEW_C, pd2)
    _save(fig, 'aug_add_after.png')

    print(f'  [aug] crop {AUG_STEM}@{AUG_WIN}: {len(xy)} pores, {len(e)} GT edges')
    print(f'  [aug] drop: pore B=deg{deg[b]} at ({xy[b, 0]:.0f},{xy[b, 1]:.0f}), '
          f'bridge A-C length {np.linalg.norm(xy[a] - xy[c]):.1f}px '
          f'({np.linalg.norm(xy[a] - xy[c]) / d_spacing:.2f} d)')
    print(f'  [aug] split: edge A-C length {L:.1f}px, t={t:.3f}, '
          f'perp offset {perp:+.2f}px')


def main():
    print('Section 3.2 -- candidate construction')
    candidate_panels()
    print('Section 3.7 -- online tilted source cropping')
    centre, _ = source_panel()
    crop_comparison(centre)
    print('Section 3.7 -- topology-aware pore augmentation')
    pore_aug_panels()
    print('\ndone ->', OUT)


if __name__ == '__main__':
    main()
