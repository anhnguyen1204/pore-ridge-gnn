# Data

The images come from the **PolyU High-Resolution-Fingerprint (HRF) database**
(Hong Kong Polytechnic University), which is distributed under a license agreement
and is therefore **not included** in this repository. Without it, everything except
training/evaluation on real data still runs: `python scripts/smoke_test.py` falls back
to generated synthetic data.

## What is needed

| Role | Source | Size |
| --- | --- | --- |
| Train | 24 PolyU-HRF **DB II** fingerprints, 640×480, with pore and ridge-edge annotations | listed under `train_sources` in `fingerprint_tracing_split.json` |
| Validation | 54 fixed 320×240 crops (3×3 grid) of 6 further DB II fingerprints | `val_sources` / `val_ids` (247–300) |
| Test | the 30 annotated 320×240 **DBI-A** images | ids 1–30 |

Pore locations: DBI-A from Wang et al. (2017), DB II from Teixeira & Leite (TPAMI 2017).
Ridge-edge annotations (which pores are joined by a ridge) were made by our research
group and are not public; contact the author about access (any sharing is subject to
the PolyU license).

## Expected layout (relative to the repo root, or to `$PORE_DATA_ROOT`)

```
fingerprint_tracing/ground_truth/template_im/{stem}.jpg       640x480 DB II sources
fingerprint_tracing/ground_truth/template_ann_txt/{stem}.txt  pores, one "y x" per row
fingerprint_tracing/annotated/template_edges/{stem}.txt       edges, "i j" pore-index pairs
PoreGroundTruthSampleimage/{id}.bmp                           320x240 val (247-300) / test (1-30)
PoreGroundTruthMarked/{id}.txt                                pores, one "y x" per row
PoreGroundTruthEdge/{id}.txt                                  edges, "i j" pore-index pairs
fingerprint_tracing_split.json                                (committed)
```

Coordinates are `(row, col)` = `(y, x)` in the files; the code converts to `(x, y)`.

## Leakage check

The split is grouped by **source fingerprint**: all crops of one fingerprint are on the
same side, so overlapping crops cannot leak between train and validation. The test
images (DBI-A) come from a different acquisition session than every train/validation
image (DB II) and are used only for the final scores — the decision threshold and all
model selection use validation only (`scripts/eval_runs.py`).
