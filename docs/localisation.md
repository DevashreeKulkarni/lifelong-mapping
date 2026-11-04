# Cold-start relocalisation (simulation)

Localises frames of later sessions in the reference session (S1) with no prior pose.
Code: `src/lifelong/localisation/` (`geometry.py`, `models.py`), `scripts/localise.py`.

```bash
python scripts/localise.py --query S1b S2 S3 --brute-force --min-consistency 0.8
```

Needs the packages in `requirements-loc.txt` (CPU PyTorch is enough). The first run downloads SALAD, DINOv2 and
SuperPoint/LightGlue weights (~700 MB) and builds the S1 keyframe database (~2.5 min, cached in
`results/localisation/cache/`).

## Method

1. **Keyframe database:** every 3rd frame of S1 (170 keyframes): SALAD global descriptor, SuperPoint keypoints, and
   each keypoint's 3D world position from the keyframe's depth and ground-truth pose.
2. **Retrieval:** the query's SALAD descriptor picks the top 5 keyframes (cosine similarity).
3. **Matching:** SuperPoint + LightGlue between the query and each candidate. (LightGlue replaces SuperGlue from the
   original plan: simpler install and much faster on CPU.)
4. **PnP + RANSAC** on (3D world point, 2D query pixel), refined with Levenberg-Marquardt; ≥ 15 inliers required.
   PnP returns world-to-camera, which is inverted to compare with `poses.npy` (camera-to-world).
5. **Depth check:** each candidate pose places the query's own depth in the world; it is compared with the keyframe's
   depth (same surface within 5 cm = consistent; in front of what the keyframe saw = violation; behind = occluded,
   ignored). The most consistent candidate wins and is rejected below 0.8 consistency.
6. **Brute force (cold-start comparison):** the same, against all 170 keyframes instead of the top 5.

Queries: frame 0 of each session (cold start) + 20 evenly spaced frames, for S1b, S2 and S3 (63 in total).
Success = within 10 cm and 5°. Outcomes are split into success, **wrong pose** (a pose returned but outside the
threshold, the harmful case) and **refused** (no pose returned).

## Results (63 queries)

| Method | Success | Wrong pose | Refused | Median error |
|---|---|---|---|---|
| Retrieval only (top-1 keyframe pose) | 11% | – | – | – |
| Top-5 + PnP, most inliers ("plain") | 78% | 8% | 14% | 1.0 cm, 0.26° |
| Top-5 + PnP + depth check | **81%** | **3%** | 16% | 1.2 cm, 0.27° |
| Cold start (3), brute force + depth check | 3/3 | 0 | 0 | 0.6 cm, 0.14° |

About 2.5 s per query on a laptop CPU (brute force about 50 s). Full table per session: `docs/RESULTS.md`.

## Failure cases

- **Refusals** are low-texture views (blank walls, close-ups): few keypoints, ambiguous retrieval. Example images in
  `results/figures/loc_failure_*.png`.
- **Wrong poses** come mainly from repeated objects (ReplicaCAD has duplicate beanbags, chairs, plants, lamps) and
  from views dominated by flat surfaces. The depth check catches pose errors that move surfaces towards or away from
  the camera, but not a shift *along* a flat wall (S1b frame 140: 68 cm off with consistency 1.00). ICP against the
  reference map is the planned fix.
- The 0.8 threshold was chosen on S2 (frame 469: 23 cm off, consistency 0.73); every successful query in all
  sessions scored ≥ 0.95.
- Simulation: exact keyframe poses and noise-free depth, so these numbers are an upper bound.
