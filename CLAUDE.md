# CLAUDE.md

Guidance for working in this repo. Fingerprint **pore-connectivity** research: given a
fingerprint image and its detected pores (minutiae-like keypoints), predict which pairs
of pores are connected by a ridge. Framed as **binary edge classification on a graph**.

## Layout

- **`src/`** — all code (see Code map below).
- **`visualization/`** — analysis/figure-generation notebooks, not part of training.
- **`PoreGroundTruthSampleimage/`, `PoreGroundTruthMarked/`, `PoreGroundTruthEdge/`** —
  the 320×240 image/pore/edge dataset, val+test ids only (see Data below).
- **`fingerprint_tracing/`** — the 640×480 source images used for online train-time cropping.
- **`runs/`** — training checkpoints + logs, named `{name}_seed{n}.pt` by the manifest
  `configs/sweep.toml` (`base`, `abl_*`, `sweep_*`); `runs/eval_summary.json` is the
  output of `scripts/eval_runs.py` that the report's tables come from. Checkpoints,
  logs and the PolyU data dirs are git-ignored (licensed data; see `DATA.md`).
- **`scripts/`** — evaluation (`eval_runs.py`), analysis behind each report table
  (`error_by_degree.py`, `candidate_stats.py`, `training_summary.py`), and the
  `smoke_test.py` (+ `make_synthetic_data.py`, used when the real data is absent).
- **`report/`** — course report LaTeX source and `Nguyen_report.pdf`.
- **`fingerprint_tracing_split.json`** — see Data below. Data paths resolve against
  `PORE_DATA_ROOT` (env var, default `.`), see `helper.py`.

## Problem framing

- **Nodes** = pores (keypoints), given as `(y, x)` pixel coordinates in the GT files.
- **Candidate edges** = all pore pairs within `gamma * d` of each other, where
  `d = sqrt(H*W / N)` is the mean pore spacing (`build_candidate_edges_gamma_d`).
- **Task** = classify each candidate edge as a true ridge connection (1) or not (0).
- Heavy class imbalance: neg/pos ≈ 35× → handled via `pos_weight` BCE.
- Metric = best-F1 over a threshold sweep on validation (`best_f1_sweep`).

## Data

- **Images are 320×240 grayscale BMP** (W=320, H=240). These are *crops* of 30
  **640×480 sources** in `fingerprint_tracing/ground_truth/template_im/`, originally cut
  on a fixed 3×3 grid (stride 160/120, 9 crops/source) by a preprocessing script that has
  since been removed from the repo (superseded by online cropping — see gotchas).
- `PoreGroundTruthSampleimage/{id}.bmp` — image.
- `PoreGroundTruthMarked/{id}.txt` — pore coords, **`(y, x)` = (row, col)**. Note the
  ordering: code swaps to `(x, y)` internally via `pores_xy`.
- `PoreGroundTruthEdge/{id}.txt` — GT edges as index pairs into the pore list.
- Split: `fingerprint_tracing_split.json` — 216 train / 54 val ids, grouped by source
  fingerprint (24 train sources / 6 val sources) to avoid leakage. Test = ids 1–30.
  **Only val (247–300) and test (1–30) ids' files still exist on disk** — the 216
  train-id files (31–246) were deleted from all three `PoreGroundTruth*` folders since
  training no longer reads fixed crops (see "Training always crops online..." below);
  keeping them around would have been dead weight.
- Image normalization stats (computed once over the 216 train imgs, [0,1] scale, before
  those files were deleted): `IMG_MEAN=0.578754`, `IMG_STD=0.170114` — hardcoded in
  `src/helper.py`, still correct since the underlying source pixels haven't changed.

## Code map

All code lives in `src/`; run scripts from the repo root (e.g. `python src/train1.py`) so
the relative data paths above resolve.

- **`src/helper.py`** — everything data-side:
  - Graph construction (`build_pyg_data_one_sample`), returns a PyG `Data` object.
  - Edge features (`edge_geom`, dim **4**): `[length/max_dist, sin θ, cos θ, profile_var]`.
    `profile_var` = variance of the CNN-input intensity profile sampled along the edge
    (true edges follow one ridge → low variance).
  - `to_bidirectional` — duplicates each undirected edge into both directions; reversed
    edges negate `[sin, cos]` and traverse the `k` CNN sample points in reverse, so the
    angle and the profile agree on direction. Eval averages the two directions' probs.
    The edge angle is always the directional `(sin θ, cos θ)` encoding (see gotchas: the
    axial `2theta` alternative was removed).
  - **Augmentations** (train only, each with its own probability): hflip, vflip, coord
    noise, `drop_pores` (removes low-degree pores, **bridges** degree-2 gaps as positive
    edges), `add_pores` (splits a true edge by inserting a midpoint pore). Photometric aug
    via `make_train_aug` (ColorJitter + GaussianBlur). All of these live in
    `augment_and_build`, shared by the online-crop train loader and the fixed-crop
    val/test loader (`load_graph_by_id`).
  - **Online source cropping** (`SourceCropPoreDataset`, train only, the only training
    path — see gotchas) — cuts a fresh 320×240 window out of the 640×480 source every
    time a sample is drawn, tilted by a random angle, instead of reusing fixed grid crops.
- **`src/architecture.py`** — model:
  - `FingerprintBackbone` — resnet18 truncated after layer2 (1-channel input, output
    stride 8), projected to `backbone_channels`; plus `bilinear_sample_fm_differentiable`,
    the `grid_sample`-based feature lookup it feeds.
  - `RidgeGraphNet` — node/edge feature projection → 4 rounds of `TransformerConv` (node
    update) + `SimpleEdgeUpdate` (MLP edge update, both residual) → per-edge logit. Node
    features = bilinear-sampled CNN feature at the pore + normalized coords; edge
    features = `k` bilinear CNN samples along the edge + `edge_geom`.
- **`src/losses.py`** — `degree_loss` (node-degree cardinality prior; squared error
  between predicted and GT node degree, where predicted degree = sum of a node's
  outgoing directed-edge probs on the bidirectional graph). It has an `over_weight`
  param to penalize over-prediction harder, **but `batch_total_loss` calls it with the
  default `over_weight=1.0`, so as actually trained the degree term is symmetric** — the
  asymmetric 2× branch is implemented but never enabled. `batch_total_loss` = main term
  + `degree_lambda` * degree term. The main term is a `pos_weight` BCE (`pos_weight =
  neg/pos`, ~35× imbalance) that *also* supports a `minutia_weight` up-weighting edges
  incident to a GT degree≥3 node — **but `train1.py` sets `minutia_weight=1.0`, so all
  runs use plain `pos_weight` BCE with the minutia weighting off** (`batch_total_loss`'s
  own default is 3.0; don't assume it from the signature). Plus the `best_f1_sweep` metric.
- **`src/train1.py`** — training entry point. Run with `python src/train1.py` (from the
  repo root). Saves best-val-F1 checkpoint (dict with state_dict + metadata + loss/F1
  history) to `runs/theta_sourcecrop[_pretrained][_stride4]_seed{seed}.pt` by default.
- **`src/model_loader.py`** — `load_checkpoint(path)` → `(model, meta)`, reconstructs the
  model from checkpoint metadata.
- **`visualization/`** — `visualize_results.ipynb`, `visualize_aug.ipynb`,
  `architecture_diagram.ipynb`, `visualize_source_crop.ipynb`,
  `visualize_source_templates.ipynb`, `fingerprint_tracing_crop_preview.ipynb`,
  `viz_source_crop_check.ipynb` (numeric + visual check of the online source cropping
  transform — see "Verifying the tilt" below). All analysis/figure generation, not part
  of training. Each sets its own working directory to the repo root at the top
  (`os.chdir(...)`) since they live one level down, in `visualization/`. Figures render
  inline via `plt.show()` only — none of these notebooks write image files to disk.

## Key conventions & gotchas

- **Coordinate order**: GT files are `(y, x)`; internal `pores_xy` is `(x, y)`. Watch the
  swap at the top of `build_pyg_data_one_sample`.
- **Coordinate normalization — two uses, two OPPOSITE correct conventions.** Do not
  "unify" them; they are not the same thing and both are already correct.
  - *Coords as a **geometry feature*** (`src/helper.py`'s `normalize_xy` branch;
    `src/architecture.py`'s `node_xy`, concatenated with the CNN feature into `node_proj`) →
    must be **isotropic**: divide BOTH axes by one scalar, `max(W-1, 1)`. These are spatial
    values the GNN reasons with alongside `edge_geom`, which is in raw pixels. Per-axis
    `x/(W-1)`, `y/(H-1)` on a 320×240 image stretches y by 319/239 ≈ 1.33×, distorting
    distances/angles and breaking rotation aug. Both files already do this.
  - *Coords as a **sampling index*** (`src/architecture.py` `_coords_to_grid` → `F.grid_sample`)
    → must stay **anisotropic** (`x/(W-1)`, `y/(H-1)`). This is not geometry, it is
    grid_sample's indexing convention: −1..+1 spans EACH axis independently. Making it
    isotropic squashes y into 239/319 = 75% of the range, so a pore at the bottom edge
    (y=239) reads features from ~3/4 up the image — measured: 21.73 vs the correct 29.00
    feature-map row, i.e. off by 7.3 rows. The current code is exact to 0.01 rows.
  - History: an earlier version of this file claimed both sites were anisotropic and should
    be "fixed". That was wrong on both counts — the geometry site was already isotropic (as
    of 2026-07-09, before every checkpoint in `runs/`), and isotropising the grid_sample
    site would introduce the bug above.
- **`edge_geom_dim = 4`** currently (len, sinθ, cosθ, profile_var). `src/architecture.py`'s
  constructor and `src/model_loader.py`'s fallback both still *default* to 3 (pre-`profile_var`
  convention) if a checkpoint doesn't record it — harmless for every checkpoint in `runs/`
  (all saved with `edge_geom_dim` explicitly), but check the checkpoint metadata before
  assuming 3 vs 4 for anything else.
- **Edge angle encoding is fixed to directional `theta`** — `edge_geom` uses `(sin θ,
  cos θ)`, negated on the reversed half of `to_bidirectional`; the `k` CNN sample points
  are always flipped there too (slot 0 is always the source end). There is no longer an
  angle-mode switch: the old `--angle-mode` flag and the `double_angle` parameter that
  threaded through `helper.py` were **removed** — `theta` was the only kept behaviour.
  - Why θ (kept, for the record): measured over 3 theta seeds vs 3 axial (`2theta`,
    `(sin 2θ, cos 2θ)` copied verbatim on reversal) runs, theta's *worst* run beat every
    axial run on val F1, val loss AND test loss with no overlap (theta test loss
    0.0205–0.0228 vs axial 0.0265–0.0283; val F1 0.9873–0.9885 vs 0.9846–0.9862), likely
    because `TransformerConv` message passing is itself directional. A third variant,
    `2theta_noflip` (axial angle *and* unflipped samples), scored with `2theta`, showing
    the axial encoding itself was the cost.
  - The legacy `2theta*` checkpoints from that comparison have since been deleted;
    `model_loader` no longer records or applies `angle_mode`.
- **Training always crops online from the 640×480 sources** (`SourceCropPoreDataset`) —
  cuts a fresh 320×240 window on every `__getitem__`, tilted by a random angle, instead of
  reusing fixed grid crops. The old fixed-crop training path (a preprocessing script that
  pre-cut a 3×3 grid per source, plus a `RandomAugmentedPoreDataset` loader and a
  `--crop-mode` flag to pick between them) has been removed — online cropping fully
  replaced it. **Val/test still use fixed crops** — val is the 54 grid crops from the 6
  held-out sources, test is ids 1–30 — both read straight from
  `PoreGroundTruthSampleimage/` via `load_graph_by_id`, untouched by this.
  - ⚠️ Cropping the 320×240 files at train time would be a **no-op** — they are already
    exactly 320×240. Online cropping must read the 640×480 sources. Verified: reading a
    source and cutting a grid window reproduces the stored `.bmp` **bit-exactly** (pixels,
    pores and edges), so the pixel domain is unchanged and `IMG_MEAN`/`IMG_STD` still hold.
  - **A tilted 320×240 window fits inside a 640×480 source at ANY angle** — worst-case
    bounding box is its 400px diagonal, and 400 < 480. So the tilt never clips or pads.
    This is why the tilted crop is strictly better than rotating a *finished* 320×240 crop
    (the old approach, no longer in the repo): that deletes ~7.3% of pores (measured,
    ±20°) and pads corners with flat mean-grey, whereas a tilted source crop drops no
    pores and fills corners with real ridges.
  - **Verifying the tilt** (`visualization/viz_source_crop_check.ipynb` draws it; the numbers are below). The
    transform is only correct if the *pixel* path (`scipy_affine`) and
    the *pore* path (its algebraic inverse) agree — if they drift apart, ridges and labels
    silently decouple and nothing errors. The check that actually pins them together:
    plant a grid of dots across the window, map them, and compare each pore coord to where
    its pixel really landed. Correct ⇒ ≤1.4px (the dot/argmax quantization floor); a 3px
    pore drift ⇒ ~5px; a 2° angle error ⇒ ~6.4px. Use a **grid incl. corners**, not a
    centre dot: a centre dot has a ~11px lever arm and misses a 2° error entirely (0.4px).
    ⚠️ **`profile_var` does NOT validate this** — it measures whether an edge runs
    *parallel* to ridges, not whether pores sit *on* them, so a uniform 3px drift scores
    *higher* (3.9×) than the correct transform (3.0×). It only catches gross faults like an
    x/y swap (collapses to 1.25×). Don't use it as a geometry check.
  - `--crop-rot-p` (default 0.5) is the probability of tilting at all. The other draws are
    axis-aligned at *integer* offsets and take a pixel-exact fast path — no interpolation
    blur, matching val/test, which are never resampled. At 1.0 every train image is
    resampled while val/test are not, which opens a blur domain gap. `--crop-rot-max`
    (default 45.0) is the tilt range.
  - A random window can land on a blank margin, which the fixed grid never could (the old
    offline script just discarded those). `sample_source_crop` rejection-samples against
    an 80-pore/50-edge floor, falling back to the richest window seen.
  - `--samples-per-source` (default 9) keeps the epoch at 24×9=216 with the same
    per-source balance as the old fixed grid, so epoch count and the LR schedule stay
    comparable. Index→source is deterministic; only the window is random.
- **Checkpoints**: the headline model is `runs/base_seed{0,1}.pt`; every ablation/sweep
  row is "base minus one override" per `configs/sweep.toml`. The operating threshold is
  always re-derived on validation (`best_thr` in the checkpoint, or `eval_runs.py`); the
  old `global_threshold.json` was stale and has been removed.

## Environment

- Deps pinned in `requirements.txt` (torch 2.12, torchvision 0.27, torch-geometric 2.7,
  numpy 2.4, scipy 1.17). Virtualenv at `.venv/`.
- Training auto-selects CUDA if available, else CPU.
