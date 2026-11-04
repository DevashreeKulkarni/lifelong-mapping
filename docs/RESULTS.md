# Lifelong mapping: simulation results

Generated 2026-11-04 14:04 by `scripts/run_all.py`, commit `5e188fd`. Reference session S1; queries S1b, S2, S3 (Habitat, ReplicaCAD apt_0).

## Pipeline run

| Stage | Status | Time (s) | Note |
|---|---|---|---|
| check | ok | 10 | all sessions passed |
| maps | ok | 57 | mesh + top-down per session |
| changes | ok | 58 |  |
| localise | ok | 497 | full |

## Change detection


| Pair | Detections | Correct | False | GT changes | Found | Precision | Recall | F1 | Recall small | Recall medium | Recall large |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 vs S1b (control) | 0 | - | 0 (false alarms) | 0 | - | - | - | - | - | - | - |
| S1 vs S2 | 4 | 4 | 0 | 4 | 4 | 1.00 | 1.00 | 1.00 | 1/1 | 1/1 | 2/2 |
| S1 vs S3 | 4 | 4 | 0 | 4 | 4 | 1.00 | 1.00 | 1.00 | 1/1 | 2/2 | 1/1 |

A detection is correct if its type matches and its centroid lies inside a ground-truth box grown by 10 cm. Size = largest side of the GT box: small < 0.7 m, medium 0.7-1.2 m, large > 1.2 m. Simulation has no sensor noise, so these numbers are an upper bound.

Settings: surface=tsdf, voxel_size=0.02, depth_max=6.0, weight_threshold=3.0, tsdf_every=2, block_count=10000, vis_every=2, free_margin=0.04, occ_tol=0.03, min_free=3, min_ratio=0.8, self_filter=True, self_min_occ=2, self_max_free_ratio=0.1, cluster_voxel=0.05, dilate=1, min_cluster_points=150, min_cluster_extent=0.1, match_margin=0.1

## Relocalisation


Keyframes: every 3 frames of S1 (170). Top-k = 5, min inliers = 15, depth check: consistency >= 0.8. Success = within 10 cm and 5 deg. Device: cpu.

| Session | Queries | Method | Success % | Wrong pose % | Refused % | Median t err (cm) | Median R err (deg) | Retrieval-only success % | Median time (s) |
|---|---|---|---|---|---|---|---|---|---|
| S1b | all (21) | plain | 71 | 14 | 14 | 1.0 | 0.33 | 14 | 2.4 |
| S1b | cold start (1) | plain | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 3.0 |
| S1b | all (21) | depth-check | 76 | 10 | 14 | 1.1 | 0.25 | 14 | 2.4 |
| S1b | cold start (1) | depth-check | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 2.7 |
| S1b | cold start (1) | brute+depth | 100 | 0 | 0 | 0.6 | 0.16 | 0 | 53.4 |
| S2 | all (21) | plain | 71 | 10 | 19 | 1.4 | 0.28 | 14 | 2.6 |
| S2 | cold start (1) | plain | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 3.2 |
| S2 | all (21) | depth-check | 76 | 0 | 24 | 1.8 | 0.36 | 14 | 2.5 |
| S2 | cold start (1) | depth-check | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 3.1 |
| S2 | cold start (1) | brute+depth | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 50.6 |
| S3 | all (21) | plain | 90 | 0 | 10 | 1.0 | 0.20 | 5 | 2.5 |
| S3 | cold start (1) | plain | 100 | 0 | 0 | 1.0 | 0.16 | 0 | 2.6 |
| S3 | all (21) | depth-check | 90 | 0 | 10 | 1.2 | 0.24 | 5 | 2.6 |
| S3 | cold start (1) | depth-check | 100 | 0 | 0 | 1.2 | 0.17 | 0 | 2.6 |
| S3 | cold start (1) | brute+depth | 100 | 0 | 0 | 1.1 | 0.14 | 0 | 37.0 |
| **All** | all (63) | plain | 78 | 8 | 14 | 1.0 | 0.26 | 11 | 2.5 |
| **All** | cold start (3) | plain | 67 | 33 | 0 | 1.0 | 0.16 | 0 | 3.0 |
| **All** | all (63) | depth-check | 81 | 3 | 16 | 1.2 | 0.27 | 11 | 2.5 |
| **All** | cold start (3) | depth-check | 67 | 33 | 0 | 1.2 | 0.17 | 0 | 2.7 |
| **All** | cold start (3) | brute+depth | 100 | 0 | 0 | 0.6 | 0.14 | 0 | 50.6 |

Wrong pose = a pose was returned but it is outside the success threshold (the harmful case).
Refused = no pose returned (too few inliers, or rejected by the depth check). Medians count refusals as infinite.
plain = best of the top-k candidates by PnP inliers. depth-check = best by depth consistency, rejected below the threshold.
Retrieval-only = take the top-1 keyframe's pose as the answer (no matching, no PnP).
Simulation has no sensor noise and exact keyframe poses, so these numbers are an upper bound.

## Figures

- `results/figures/change_S1b.png`
- `results/figures/change_S2.png`
- `results/figures/change_S3.png`
- `results/figures/cloud_S1_S2_S3.png`
- `results/figures/cloud_topdown_S1.png`
- `results/figures/cloud_topdown_S2.png`
- `results/figures/loc_failure_S1b_f0000.png`
- `results/figures/loc_failure_S1b_f0070.png`
- `results/figures/loc_failure_S1b_f0140.png`
- `results/figures/map_S1.png`
- `results/figures/map_S1b.png`
- `results/figures/map_S2.png`
- `results/figures/map_S3.png`
- `results/figures/topdown_S2.png`
- `results/figures/topdown_S3.png`
