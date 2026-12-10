import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import affine_transform as scipy_affine
from torch_geometric.data import Data
from torchvision import transforms


# Dataset-level image normalisation statistics, computed over the 216 training
# images (in [0,1] scale). Applied identically at train/val/test time.
IMG_MEAN = 0.578754
IMG_STD  = 0.170114


# ── Data location ────────────────────────────────────────────────────────────
#
# Every data path below is resolved against DATA_ROOT. It defaults to the current
# directory (scripts are run from the repo root), and can be pointed elsewhere with
# the PORE_DATA_ROOT environment variable -- scripts/smoke_test.py uses that to run
# the full pipeline on a tiny generated dataset without touching the real one.
# Read once at import time, so set the variable before importing this module.

DATA_ROOT  = Path(os.environ.get("PORE_DATA_ROOT", "."))
SPLIT_PATH = DATA_ROOT / "fingerprint_tracing_split.json"
DEFAULT_TEST_IDS = list(range(1, 31))   # PolyU-HRF DBI-A, the 30 annotated images


def load_split(split_path=None):
    """Read the split JSON.

    Output: dict with train_sources / val_sources / val_ids, plus test_ids
            (taken from the file when present, else the 30 DBI-A ids).
    """
    with open(split_path or SPLIT_PATH) as f:
        split = json.load(f)
    split.setdefault('test_ids', DEFAULT_TEST_IDS)
    return split


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_pores(path):
    """Read the pore coordinates for one sample.

    Input:  path -- whitespace-delimited GT file, one (y, x) per row.
    Output: [N,2] float array of (y, x) rows; a single row is kept 2D.
    """
    arr = np.loadtxt(path, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr

def load_edges(path):
    """Read the ground-truth edges for one sample.

    Input:  path -- whitespace-delimited GT file, one index pair per row.
    Output: [E,2] int array of pore-index pairs; a single row is kept 2D.
    """
    e = np.loadtxt(path, dtype=int)
    if e.ndim == 1:
        e = e[None, :]
    return e


# ── Online source cropping ───────────────────────────────────────────────────
#
# Training crops are cut live from the 640x480 source fingerprints in
# fingerprint_tracing/ every time a sample is drawn. Working from the full source
# gives ~77k distinct integer-offset windows per source, plus arbitrary tilt
# angles. Cutting an axis-aligned grid window from a source reproduces the stored
# 320x240 .bmp bit-exactly, so the pixel domain -- and the IMG_MEAN/IMG_STD above
# -- are unchanged.

SRC_IMAGE_DIR = DATA_ROOT / "fingerprint_tracing/ground_truth/template_im"
SRC_PORE_DIR  = DATA_ROOT / "fingerprint_tracing/ground_truth/template_ann_txt"
SRC_EDGE_DIR  = DATA_ROOT / "fingerprint_tracing/annotated/template_edges"
CROP_IMAGE_DIR = DATA_ROOT / "PoreGroundTruthSampleimage"
CROP_PORE_DIR  = DATA_ROOT / "PoreGroundTruthMarked"
CROP_EDGE_DIR  = DATA_ROOT / "PoreGroundTruthEdge"

CROP_W, CROP_H = 320, 240
# Acceptance floor: a crop must hold at least this many pores/edges to be used, so
# windows landing on a sparse margin are rejected (see sample_source_crop).
MIN_PORES, MIN_EDGES = 80, 50

_SOURCE_CACHE = {}


def load_source(stem):
    """Load one 640x480 source fingerprint with its pores and edges, cached per process.

    Input:  stem -- source filename without extension.
    Output: (img [480,640] uint8, pores_yx [N,2] float32, edges [E,2] int64).

    Cached so each DataLoader worker pays the disk read only once; uint8 keeps the
    24 train sources at ~7MB per worker.
    """
    if stem not in _SOURCE_CACHE:
        img   = np.array(Image.open(SRC_IMAGE_DIR / f"{stem}.jpg").convert("L"), dtype=np.uint8)
        pores = load_pores(SRC_PORE_DIR / f"{stem}.txt").astype(np.float32)
        edges = load_edges(SRC_EDGE_DIR / f"{stem}.txt").astype(np.int64)
        _SOURCE_CACHE[stem] = (img, pores, edges)
    return _SOURCE_CACHE[stem]


def crop_source_graph(img_np, pores_yx, edges, cx, cy, angle_deg,
                      crop_w=CROP_W, crop_h=CROP_H):
    """Cut a (possibly tilted) window out of a source and remap its pores/edges.

    Input:  img_np [H,W] source, pores_yx [N,2] (y,x), edges [E,2]; (cx,cy) window
            centre in source pixels, angle_deg tilt, crop_w/crop_h output size.
    Output: (crop [crop_h,crop_w] float32, pores_local [M,2] float32 in crop coords,
            edges_local [M2,2] int64 re-indexed to the kept pores).

    A rotated 320x240 rect's worst-case bounding box is its 400px diagonal and the
    sources are 640x480, so the window fits at ANY angle -- every output pixel is real
    image data and the corners hold real ridges, never padding. Pores are mapped by
    the exact inverse of the pixel transform; edges with an endpoint outside are dropped.
    """
    ou, ov = (crop_w - 1) / 2.0, (crop_h - 1) / 2.0
    local = np.empty_like(pores_yx)

    # Test the OFFSET, not the centre: a 320-wide window at integer x0 is centred at
    # x0+159.5, so `cx == int(cx)` would never hold and this path would never run.
    x0f, y0f = cx - ou, cy - ov
    if angle_deg == 0.0 and x0f == int(x0f) and y0f == int(y0f):
        # Axis-aligned at an integer offset is a pure slice: no resampling, so the
        # crop is pixel-identical to the source (and to val/test, which are never
        # resampled). The affine path below is numerically identical here (bilinear
        # at integer coords is exact) but ~200x slower, so this is speed, not correctness.
        x0, y0 = int(x0f), int(y0f)
        crop = img_np[y0:y0 + crop_h, x0:x0 + crop_w].astype(np.float32)
        local[:, 0] = pores_yx[:, 0] - y0
        local[:, 1] = pores_yx[:, 1] - x0
    else:
        rad = np.deg2rad(angle_deg)
        ca, sa = np.cos(rad), np.sin(rad)
        # scipy maps OUTPUT (v,u) -> INPUT (y,x) as  in = M @ out + offset, which
        # inverts the crop-local -> source map
        #   x_src = cx + ca*(u-ou) - sa*(v-ov)
        #   y_src = cy + sa*(u-ou) + ca*(v-ov)
        M      = np.array([[ca, sa], [-sa, ca]], dtype=np.float64)
        offset = np.array([cy - sa * ou - ca * ov,
                           cx - ca * ou + sa * ov], dtype=np.float64)
        crop = scipy_affine(img_np.astype(np.float32), M, offset=offset,
                            output_shape=(crop_h, crop_w), order=1, mode='nearest')
        dx = pores_yx[:, 1] - cx
        dy = pores_yx[:, 0] - cy
        local[:, 1] =  ca * dx + sa * dy + ou      # u
        local[:, 0] = -sa * dx + ca * dy + ov      # v

    keep = ((local[:, 1] >= 0) & (local[:, 1] <= crop_w - 1) &
            (local[:, 0] >= 0) & (local[:, 0] <= crop_h - 1))
    old_to_new = np.full(len(pores_yx), -1, dtype=np.int64)
    old_to_new[keep] = np.arange(int(keep.sum()))
    local = local[keep]

    if len(edges):
        valid = keep[edges[:, 0]] & keep[edges[:, 1]]
        local_edges = old_to_new[edges[valid]]
    else:
        local_edges = np.zeros((0, 2), dtype=np.int64)

    return crop, local.astype(np.float32), local_edges.astype(np.int64)


def sample_crop_window(rng, rot_max=45.0, rot_p=0.5, src_w=640, src_h=480,
                       crop_w=CROP_W, crop_h=CROP_H):
    """Sample a random window placement that lies fully inside the source.

    Input:  rng; rot_max/rot_p (tilt range and probability), src_w/src_h source size,
            crop_w/crop_h window size.
    Output: (cx, cy, angle_deg) -- window centre in source pixels and tilt.

    With probability rot_p the window is tilted; otherwise it is axis-aligned at an
    integer offset, which crop_source_graph() cuts with no interpolation blur (the
    val/test images are likewise never resampled).

    The centre is chosen by sampling a target anchor point uniformly over the WHOLE
    source, then clamping it to the nearest position that keeps the window fully
    inside -- not by sampling the centre uniformly over its own valid range. The two
    differ because the valid centre range shrinks near the source border (sharply
    under tilt, whose AABB margin grows with angle): sampling the centre directly
    gives a centre-peaked coverage density that starves the periphery, whereas
    anchor+clamp flattens that density and piles the clamped draws up exactly at the
    boundary -- i.e. onto the windows that reach closest to the edge -- instead of
    discarding them toward the centre.
    """
    if rot_p > 0.0 and float(rng.random()) < rot_p:
        angle  = float(rng.uniform(-rot_max, rot_max))
        rad    = np.deg2rad(angle)
        ca, sa = abs(np.cos(rad)), abs(np.sin(rad))
        bw = crop_w * ca + crop_h * sa      # AABB of the tilted window
        bh = crop_w * sa + crop_h * ca
        target_x = float(rng.uniform(0, src_w - 1))
        target_y = float(rng.uniform(0, src_h - 1))
        cx = float(np.clip(target_x, bw / 2.0, (src_w - 1) - bw / 2.0))
        cy = float(np.clip(target_y, bh / 2.0, (src_h - 1) - bh / 2.0))
        return cx, cy, angle
    lo_x0, hi_x0 = 0, src_w - crop_w
    lo_y0, hi_y0 = 0, src_h - crop_h
    target_x = float(rng.uniform(0, src_w - 1))
    target_y = float(rng.uniform(0, src_h - 1))
    x0 = int(np.clip(round(target_x - (crop_w - 1) / 2.0), lo_x0, hi_x0))
    y0 = int(np.clip(round(target_y - (crop_h - 1) / 2.0), lo_y0, hi_y0))
    return x0 + (crop_w - 1) / 2.0, y0 + (crop_h - 1) / 2.0, 0.0


def sample_source_crop(stem, rng, rot_max=45.0, rot_p=0.5,
                       min_pores=MIN_PORES, min_edges=MIN_EDGES, max_tries=20):
    """Rejection-sample a crop of `stem` that clears the pore/edge floor.

    Input:  stem, rng; rot_max/rot_p tilt controls, min_pores/min_edges floor, max_tries.
    Output: (crop, pores_local, edges_local) -- the crop_source_graph tuple for the
            accepted window.

    A random window can land on a blank margin. Retry up to max_tries; if the source
    is too sparse to ever satisfy the floor, keep the richest window seen rather than
    failing the batch.
    """
    img, pores, edges = load_source(stem)
    src_h, src_w = img.shape
    best = None
    for _ in range(max_tries):
        cx, cy, angle = sample_crop_window(rng, rot_max=rot_max, rot_p=rot_p,
                                           src_w=src_w, src_h=src_h)
        out = crop_source_graph(img, pores, edges, cx, cy, angle)
        if len(out[1]) >= min_pores and len(out[2]) >= min_edges:
            return out
        if best is None or len(out[1]) > len(best[1]):
            best = out
    return best


# ── Graph construction ───────────────────────────────────────────────────────

def build_candidate_edges_gamma_d(pores_xy, H, W, gamma=5.0):
    """Over-connect the pores into candidate edges by proximity.

    Input:  pores_xy [N,2] (x,y), image size H/W, gamma (max length as a multiple of
            the mean spacing).
    Output: (edges_und [E,2] int64 undirected i<j pairs, d mean spacing, max_dist=gamma*d).

    Connects every pair closer than max_dist = gamma*d, where d = sqrt(H*W/N). These
    candidates are the set the model later classifies as ridge / non-ridge.
    """
    pores_xy = np.asarray(pores_xy, dtype=np.float32)
    N = pores_xy.shape[0]
    d = float(np.sqrt((H * W) / N))
    max_dist = float(gamma * d)
    dx = pores_xy[:, 0][:, None] - pores_xy[:, 0][None, :]
    dy = pores_xy[:, 1][:, None] - pores_xy[:, 1][None, :]
    dist2 = dx * dx + dy * dy
    mask = np.triu(dist2 <= max_dist * max_dist, k=1)
    ii, jj = np.nonzero(mask)
    edges_und = np.stack([ii, jj], axis=1).astype(np.int64)
    return edges_und, d, max_dist



def compute_edge_geometry(pores_xy, edges, max_dist):
    """Per-edge geometric features.

    Input:  pores_xy [N,2], edges [E,2], max_dist (length normaliser).
    Output: [E,3] float32 = [length / max_dist, sin θ, cos θ].

    The angle is directional (sin θ, cos θ); to_bidirectional negates both
    components on the reversed half (θ→θ+π flips both signs).
    """
    if edges.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    delta = pores_xy[edges[:, 1]] - pores_xy[edges[:, 0]]
    lengths = np.sqrt((delta ** 2).sum(axis=1, keepdims=True)).astype(np.float32)
    lengths = lengths / max(float(max_dist), 1e-6)
    theta = np.arctan2(delta[:, 1], delta[:, 0]).astype(np.float32)
    sin_cos = np.stack([np.sin(theta), np.cos(theta)], axis=1)
    return np.concatenate([lengths, sin_cos], axis=1).astype(np.float32)




def build_pyg_data_one_sample(img_np, pores_yx, gt_edges, gamma=5.0, k=16,
                              use_profile_var=True):
    """Assemble the PyG graph for one image + pores + GT-edges sample.

    Input:  img_np [H,W], pores_yx [N,2] (y,x), gt_edges [*,2] index pairs; gamma,
            k (sample points per edge).
    Output: PyG Data with x (node coords), edge_index, edge_geom [E,4], edge_sample_pts
            [E,k,2], y (ridge labels), img [1,H,W] normalised, pores_xy, and the scalars
            H/W/d/max_dist/k.
    """
    H, W = img_np.shape
    pores_yx = np.asarray(pores_yx, dtype=np.float32)
    pores_xy = np.stack([pores_yx[:, 1], pores_yx[:, 0]], axis=1).astype(np.float32)

    edges_und, d, max_dist = build_candidate_edges_gamma_d(pores_xy, H, W, gamma=gamma)

    betas = np.linspace(0, 1, k, dtype=np.float32)
    src_xy = pores_xy[edges_und[:, 0]]
    dst_xy = pores_xy[edges_und[:, 1]]
    sample_pts = (src_xy[:, None, :] * betas[None, :, None] +
                  dst_xy[:, None, :] * (1 - betas)[None, :, None])

    edge_geom    = compute_edge_geometry(pores_xy, edges_und, max_dist)

    # Edge intensity-profile variance: true edges follow one ridge (flat, low
    # variance); false edges cross ridges/valleys (oscillating, high variance).
    # Direction-invariant, so to_bidirectional needs no change.
    if sample_pts.shape[0] > 0:
        xs = np.clip(sample_pts[..., 0].round().astype(int), 0, W - 1)
        ys = np.clip(sample_pts[..., 1].round().astype(int), 0, H - 1)
        prof = img_np[ys, xs].astype(np.float32)                  # [E, k]
        prof = (prof - img_np.mean()) / (img_np.std())     # per-image contrast norm
        edge_var = prof.var(axis=1, keepdims=True).astype(np.float32)  # [E, 1]
    else:
        edge_var = np.zeros((0, 1), dtype=np.float32)
    if not use_profile_var:
        # Ablation: keep the column but hold it at a constant, so edge_geom_dim stays
        # 4 and the network has exactly the same parameter count as the full model.
        # The row then measures the feature's information, not a capacity change.
        edge_var = np.zeros_like(edge_var)
    edge_geom = np.concatenate([edge_geom, edge_var], axis=1).astype(np.float32)  # dim 3 -> 4


    # Isotropic (rigid) normalisation: divide BOTH coords by the same scalar so
    # pixel distances/angles are preserved up to one global factor. Using W-1
    # for x and H-1 for y (images are 320x240) would stretch y by 319/239 ~
    # 1.33x, distorting the geometry that edge_geom encodes in raw pixels and
    # that rotation aug assumes.
    s = max(W - 1, 1)
    xy_norm = (pores_xy / s).astype(np.float32)

    gt_edges = np.asarray(gt_edges, dtype=np.int64)
    if gt_edges.ndim == 1:
        gt_edges = gt_edges[None, :]
    gt_set = set()
    for u, v in gt_edges:
        u, v = int(u), int(v)
        if u != v:
            gt_set.add((min(u, v), max(u, v)))

    y_und = np.array([(1.0 if (min(int(u), int(v)), max(int(u), int(v))) in gt_set else 0.0)
                      for u, v in edges_und], dtype=np.float32)

    edge_index_und = np.stack([edges_und[:, 0], edges_und[:, 1]], axis=0)
    img_f = img_np.astype(np.float32) / 255.0
    img_tensor = torch.from_numpy((img_f - IMG_MEAN) / IMG_STD).float().unsqueeze(0)

    return Data(
        x=torch.from_numpy(xy_norm),
        edge_index=torch.from_numpy(edge_index_und).long(),
        edge_geom=torch.from_numpy(edge_geom),
        edge_sample_pts=torch.from_numpy(sample_pts),
        y=torch.from_numpy(y_und),
        img=img_tensor,
        pores_xy=torch.from_numpy(pores_xy),
        H=H, W=W, d=float(d), max_dist=float(max_dist), k=k,
    )


def to_bidirectional(data):
    """Expand each undirected candidate edge into its two directed copies.

    Input:  a Data from build_pyg_data_one_sample.
    Output: the same Data, mutated in place, with edge_index/edge_geom/edge_sample_pts/y
            doubled and is_bidirectional set (idempotent -- a second call is a no-op).

    The reversed copy re-traverses the k sample points in dst->src order and negates
    its (sin, cos); the label is shared.
    """
    if getattr(data, 'is_bidirectional', False):
        return data
    ei  = data.edge_index
    eg  = data.edge_geom
    esp = data.edge_sample_pts
    y   = data.y
    # edge_geom uses (sin θ, cos θ); reversing an edge flips θ→θ+π, which negates
    # BOTH sin and cos, so the reversed half negates columns [1:3] (length and
    # profile_var are untouched).
    eg_rev = eg.clone()
    eg_rev[:, 1:3] *= -1
    # The k CNN-sample points are always flipped, so the reversed directed edge
    # traverses them in the opposite (dst->src) order and slot 0 is always the
    # source end, matching the reversed edge_index.
    esp_rev = esp.flip(1)
    data.edge_index      = torch.cat([ei,  ei.flip(0)], dim=1)
    data.edge_geom       = torch.cat([eg,  eg_rev],     dim=0)
    data.edge_sample_pts = torch.cat([esp, esp_rev],    dim=0)
    data.y               = torch.cat([y,   y],          dim=0)
    data.is_bidirectional = True
    return data


def augment_and_build(img_np, pores, edges, gamma=5, k=16,
                      hflip_p=0.0, vflip_p=0.0,
                      noise_p=0.0, noise_std=1.0,
                      drop_pores_p=0.0, drop_pores_frac=0.03,
                      add_pores_p=0.0, add_pores_frac=0.03,
                      use_profile_var=True):
    """Apply geometric/topological augmentations, then build the graph.

    Input:  img_np [H,W], pores [N,2] (y,x), edges [E,2]; per-aug probabilities and
            strengths (hflip, vflip, coord noise, drop_pores, add_pores); gamma, k.
    Output: a bidirectional PyG Data (build_pyg_data_one_sample + to_bidirectional).

    Shared by load_graph_by_id and SourceCropPoreDataset so both go through one path.
    Photometric aug (train_aug) is a PIL op and stays with the callers.
    """
    pores = np.asarray(pores, dtype=np.float32).copy()
    edges = np.asarray(edges, dtype=int)
    H, W = img_np.shape
    if hflip_p > 0.0 and float(np.random.rand()) < hflip_p:
        img_np = np.ascontiguousarray(np.fliplr(img_np))
        pores[:, 1] = (W - 1) - pores[:, 1]
    if vflip_p > 0.0 and float(np.random.rand()) < vflip_p:
        img_np = np.ascontiguousarray(np.flipud(img_np))
        pores[:, 0] = (H - 1) - pores[:, 0]

    if noise_p > 0.0 and float(np.random.rand()) < noise_p:
        pores += np.random.normal(0, noise_std, size=pores.shape).astype(np.float32)
        pores[:, 0] = np.clip(pores[:, 0], 0, H - 1)
        pores[:, 1] = np.clip(pores[:, 1], 0, W - 1)

    if drop_pores_p > 0.0 and float(np.random.rand()) < drop_pores_p and len(pores) > 2:
        # Simulate missed pore detections. Only drop low-degree pores (deg<=2):
        # dropping a bifurcation is an ambiguous topology change. For a dropped
        # degree-2 pore B with neighbours A,C, BRIDGE A-C as a positive edge so the
        # ridge stays connected across the gap. Without this bridge the rebuilt
        # candidate A-C would be mislabeled NEGATIVE — training the model to reject
        # exactly the gap-spanning true edges it later misses at test time.
        nbrs = [[] for _ in range(len(pores))]
        for i, j in edges:
            nbrs[int(i)].append(int(j)); nbrs[int(j)].append(int(i))
        deg = np.array([len(n) for n in nbrs])
        droppable = np.where(deg <= 2)[0]
        if len(droppable) > 0:
            n_drop = max(1, int(round(len(pores) * drop_pores_frac)))
            n_drop = min(n_drop, len(droppable), len(pores) - 2)
            drop_idx = np.random.choice(droppable, size=n_drop, replace=False)
            drop_set = set(int(x) for x in drop_idx)
            bridges = [(nbrs[b][0], nbrs[b][1]) for b in drop_idx if len(nbrs[b]) == 2]
            if bridges:
                edges = np.concatenate([edges, np.array(bridges, dtype=edges.dtype)], axis=0)
            keep_mask = np.ones(len(pores), dtype=bool)
            keep_mask[drop_idx] = False
            old_to_new = np.full(len(pores), -1, dtype=int)
            old_to_new[keep_mask] = np.arange(keep_mask.sum())
            pores = pores[keep_mask]
            edges_new = [(old_to_new[i], old_to_new[j]) for i, j in edges
                         if int(i) not in drop_set and int(j) not in drop_set]
            edges = np.array(edges_new, dtype=int) if len(edges_new) > 0 else np.zeros((0, 2), dtype=int)

    if add_pores_p > 0.0 and float(np.random.rand()) < add_pores_p and len(edges) > 0:
        # Simulate a previously-missed pore now detected mid-ridge: pick a true
        # edge A-C, insert a new pore B near its middle, and SPLIT the edge into
        # A-B and B-C. This is the inverse of drop_pores: it adds true topology
        # (one ridge segment becomes two) instead of unconnected noise.
        #
        # B = midpoint + small parallel/perpendicular jitter so the split isn't
        # perfectly centred/collinear (avoids a trivial "pore on the chord
        # midpoint" shortcut; mimics ridge curvature).
        edges = np.asarray(edges, dtype=int)
        d_spacing = float(np.sqrt((H * W) / max(len(pores), 1)))  # mean pore spacing
        n_add = max(1, int(round(len(pores) * add_pores_frac)))
        n_add = min(n_add, len(edges))
        # uniform random over all true edges
        pick = np.random.choice(len(edges), size=n_add, replace=False)

        new_pores  = []
        new_edges  = []
        drop_edge  = np.zeros(len(edges), dtype=bool)
        next_idx   = len(pores)
        for ei in pick:
            a, c = int(edges[ei, 0]), int(edges[ei, 1])
            A, C = pores[a], pores[c]
            d_vec = C - A
            L = float(np.sqrt((d_vec ** 2).sum()))
            if L < 1e-6:
                continue
            u_par  = d_vec / L                                   # along A->C
            u_perp = np.array([-u_par[1], u_par[0]], np.float32) # perpendicular
            t = 0.5 + float(np.random.uniform(-0.15, 0.15))      # parallel jitter
            perp = float(np.random.uniform(-0.1, 0.1)) * d_spacing  # perp jitter (~0.1d)
            B = A + t * d_vec + perp * u_perp
            B[0] = np.clip(B[0], 0, H - 1); B[1] = np.clip(B[1], 0, W - 1)
            new_pores.append(B)
            drop_edge[ei] = True
            new_edges.append((a, next_idx))   # A-B
            new_edges.append((next_idx, c))   # B-C
            next_idx += 1

        if new_pores:
            pores = np.concatenate([pores, np.array(new_pores, dtype=np.float32)], axis=0)
            edges = np.concatenate([edges[~drop_edge],
                                    np.array(new_edges, dtype=int)], axis=0)

    data = build_pyg_data_one_sample(img_np, pores, edges, gamma=gamma, k=k,
                                     use_profile_var=use_profile_var)
    data = to_bidirectional(data)
    return data


def load_graph_by_id(sample_id, gamma=5, k=16, train_aug=None,
                     hflip_p=0.0, vflip_p=0.0,
                     noise_p=0.0, noise_std=1.0,
                     drop_pores_p=0.0, drop_pores_frac=0.03,
                     add_pores_p=0.0, add_pores_frac=0.03,
                     use_profile_var=True):
    """Load one fixed 320x240 crop by id and build its graph (the val/test path).

    Input:  sample_id; optional train_aug plus the same aug knobs as augment_and_build.
    Output: a bidirectional PyG Data with .sample_id set; images read from PoreGroundTruth*.
    """
    img = Image.open(CROP_IMAGE_DIR / f"{sample_id}.bmp").convert('L')
    if train_aug is not None:
        img = train_aug(img)
    img_np = np.array(img, dtype=np.float32)

    pores = load_pores(CROP_PORE_DIR / f"{sample_id}.txt").astype(np.float32)
    edges = load_edges(CROP_EDGE_DIR / f"{sample_id}.txt")

    data = augment_and_build(
        img_np, pores, edges, gamma=gamma, k=k,
        hflip_p=hflip_p, vflip_p=vflip_p,
        noise_p=noise_p, noise_std=noise_std,
        drop_pores_p=drop_pores_p, drop_pores_frac=drop_pores_frac,
        add_pores_p=add_pores_p, add_pores_frac=add_pores_frac,
        use_profile_var=use_profile_var,
    )
    data.sample_id = int(sample_id)
    return data


# ── Dataset ──────────────────────────────────────────────────────────────────

class SourceCropPoreDataset(torch.utils.data.Dataset):
    """Online random 320x240 crops from the 640x480 sources (train only).

    Each __getitem__ draws a fresh window from a source, tilted by a random angle, and
    returns a bidirectional PyG Data (via augment_and_build). Cropping tilted straight
    from the source fills the corners with real ridges and keeps every pore, so no
    separate whole-image rotation aug is used (that would resample twice) -- pass
    rot_p=0 to augment_and_build.

    len() is len(stems) * samples_per_source, so with the default 9 each epoch holds
    216 samples spread evenly across the sources. Index -> source is deterministic;
    only the window drawn within that source is random.
    """

    def __init__(self, stems, samples_per_source=9, gamma=5, k=16,
                 train_aug=None, crop_rot_p=0.5, crop_rot_max=45.0,
                 hflip_p=0.0, vflip_p=0.0, noise_p=0.0, noise_std=1.0,
                 drop_pores_p=0.0, drop_pores_frac=0.03,
                 add_pores_p=0.0, add_pores_frac=0.03,
                 use_profile_var=True, seed=0):
        self.stems              = list(stems)
        self.samples_per_source = samples_per_source
        self.gamma              = gamma
        self.k                  = k
        self.train_aug          = train_aug
        self.crop_rot_p         = crop_rot_p
        self.crop_rot_max       = crop_rot_max
        self.hflip_p            = hflip_p
        self.vflip_p            = vflip_p
        self.noise_p            = noise_p
        self.noise_std          = noise_std
        self.drop_pores_p       = drop_pores_p
        self.drop_pores_frac    = drop_pores_frac
        self.add_pores_p        = add_pores_p
        self.add_pores_frac     = add_pores_frac
        self.use_profile_var    = use_profile_var
        self.seed               = seed
        self._rng               = None

    def __len__(self):
        return len(self.stems) * self.samples_per_source

    @property
    def rng(self):
        # Built lazily so each DataLoader worker gets its own stream (torch's
        # per-worker base seed), instead of forking one generator and drawing
        # identical crops in every worker.
        if self._rng is None:
            base = torch.initial_seed() % (2 ** 32)
            self._rng = np.random.default_rng(base)
        return self._rng

    def __getitem__(self, idx):
        stem = self.stems[idx // self.samples_per_source]
        crop_np, pores, edges = sample_source_crop(
            stem, self.rng, rot_max=self.crop_rot_max, rot_p=self.crop_rot_p)

        if self.train_aug is not None:
            # round(), not a bare cast: the tilted path produces interpolated floats and
            # astype(uint8) truncates, which biases tilted crops ~0.5 grey levels darker
            # than the axis-aligned ones (whose values are already exact integers). That
            # would split the training set along brightness at exactly crop_rot_p.
            crop_np = np.array(
                self.train_aug(Image.fromarray(
                    np.clip(np.round(crop_np), 0, 255).astype(np.uint8))),
                dtype=np.float32)

        data = augment_and_build(
            crop_np, pores, edges, gamma=self.gamma, k=self.k,
            hflip_p=self.hflip_p, vflip_p=self.vflip_p,
            noise_p=self.noise_p, noise_std=self.noise_std,
            drop_pores_p=self.drop_pores_p, drop_pores_frac=self.drop_pores_frac,
            add_pores_p=self.add_pores_p, add_pores_frac=self.add_pores_frac,
            use_profile_var=self.use_profile_var,
        )
        data.sample_id = -1             # no fixed id: the crop is generated, not stored
        return data


def load_source_stems(split_path=None, split='train'):
    """Read the source stems for one split from the split JSON.

    Input:  split_path JSON (default: DATA_ROOT's), split name ('train' or 'val').
    Output: list of source stems for that split (e.g. the 24 train sources).
    """
    return load_split(split_path)[f'{split}_sources']


def make_train_aug(brightness=0.35, contrast=0.30, blur_kernel=3,
                   blur_sigma=(0.2, 1.0), blur_p=0.5):
    """Build the photometric augmentation pipeline (train only).

    Input:  brightness/contrast jitter strengths, blur kernel/sigma/probability.
    Output: a torchvision transform (ColorJitter then an optional GaussianBlur) that
            maps a PIL image to an augmented PIL image. ColorJitter samples the
            brightness/contrast factors uniformly from [1-x, 1+x].

    The defaults widen the training set's brightness and contrast range so the
    backbone does not key on the acquisition conditions of the training sources.

    NOTE: do not "fix" a brightness domain gap with per-image standardisation --
    brightness and contrast are affine, and standardising by an image's own mean/std
    cancels them exactly (measured: jitter effect collapses 0.761 -> 0.022), silently
    deleting this augmentation. Only the blur would survive.
    """
    return transforms.Compose([
        transforms.ColorJitter(brightness=brightness, contrast=contrast),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=blur_kernel, sigma=blur_sigma)], p=blur_p),
    ])
