# Change detection (simulation)

Finds objects added or removed between the reference session (S1) and a later session, using the TSDF maps.
Code: `src/lifelong/change/detect.py`, `scripts/detect_changes.py`; settings: `configs/change.yaml`.

```bash
python scripts/detect_changes.py --ref S1 --query S1b S2 S3
```

## Method

1. **Surfaces from the TSDF map.** Each session is fused with `integrate_session()` from `src/lifelong/mapping/tsdf.py`
   (2 cm voxels, 9 cm truncation, every 2nd frame, depth up to 6 m). Surface points are the TSDF zero crossings with
   weight ≥ 3, thinned to one per voxel.
2. **Self-consistency filter.** A surface point is kept only if its own session's depth images saw it on a surface in
   ≥ 2 frames and saw through it in < 10% of the frames that observed it. This removes TSDF artefacts (thin structures
   placed slightly differently in each session, "ghost" surfaces at object edges), which otherwise show up as
   paired false removed/added detections. About 9% of TSDF points are dropped.
3. **See-through test.** A reference point is *removed* if the query session's cameras saw through it: their depth
   lies ≥ 4 cm behind the point in ≥ 3 frames and in ≥ 80% of the frames that saw anything there. *Added* is the same
   test for query points against the reference cameras. The nearest depth in a 3×3 window is used, so pixels on object
   silhouettes don't count as "seen through". Points the other session never observed give no evidence and are never
   reported.
4. **Clustering.** Changed points are grouped by connected components on a 5 cm grid (one cell of dilation);
   clusters smaller than 150 points or 10 cm are dropped. Each cluster is one detection.

Why the depth images instead of TSDF free-space values: Open3D only stores voxels near observed surfaces, so the
empty space where a removed object used to stand is usually not in the other session's TSDF at all.

## Scoring

A detection is correct if its type matches and its centroid lies inside the ground-truth box grown by 10 cm.
Precision, recall and F1 per pair; recall by size (largest side of the GT box: small < 0.7 m, medium 0.7 to 1.2 m,
large > 1.2 m); false alarms = detections on the no-change control S1b.

## Results

| Pair | Detections | Correct | False | Found | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| S1 vs S1b (control) | 0 | – | 0 | – | – | – | – |
| S1 vs S2 | 4 | 4 | 0 | 4/4 | 1.00 | 1.00 | 1.00 |
| S1 vs S3 | 4 | 4 | 0 | 4/4 | 1.00 | 1.00 | 1.00 |

All size classes found (small 2/2, medium 3/3, large 3/3). About 1 minute for all three pairs on a laptop CPU.

## History and caveats

- First version (TSDF surfaces, no filter): recall 1.00 on S2 but 41 false alarms on S1b and 47 on S2, all paired
  removed/added clusters on thin or edge structures. Reproduced on a synthetic scene with a 2 cm shelf; the
  self-consistency filter removed them there and on S1b/S2. The filter was designed after seeing S1b/S2, so S3 is the
  held-out test; settings were frozen before running it.
- S3 first scored recall 0.75: the missed `chair_01` had been placed by the session recorder on top of 2 m kitchen
  units, where the camera never saw it. That was a data-generation bug (fixed, S3 re-recorded); see
  `docs/component_A_report.md`, section 6.
- Simulation has exact poses and noise-free depth, so these results are an upper bound. With real depth noise and
  estimated poses, `free_margin`, `occ_tol` and the filter thresholds will need retuning.
- The S3 beanbag sits in a cluttered corner (its box overlaps a cabinet and a stool) and is still detected.
