# Relocalisation in S1 (simulation, ground-truth poses)

Keyframes: every 3 frames of S1 (170). Top-k = 5, min inliers = 15, depth check: consistency >= 0.8. Success = within 10 cm and 5 deg. Device: cpu.

| Session | Queries | Method | Success % | Wrong pose % | Refused % | Median t err (cm) | Median R err (deg) | Retrieval-only success % | Median time (s) |
|---|---|---|---|---|---|---|---|---|---|
| S1b | all (21) | plain | 71 | 14 | 14 | 1.0 | 0.33 | 14 | 2.1 |
| S1b | cold start (1) | plain | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 2.2 |
| S1b | all (21) | depth-check | 76 | 10 | 14 | 1.1 | 0.25 | 14 | 2.2 |
| S1b | cold start (1) | depth-check | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 2.2 |
| S1b | cold start (1) | brute+depth | 100 | 0 | 0 | 0.6 | 0.16 | 0 | 38.5 |
| S2 | all (21) | plain | 71 | 10 | 19 | 1.4 | 0.28 | 14 | 2.4 |
| S2 | cold start (1) | plain | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 3.2 |
| S2 | all (21) | depth-check | 76 | 0 | 24 | 1.8 | 0.36 | 14 | 2.5 |
| S2 | cold start (1) | depth-check | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 3.0 |
| S2 | cold start (1) | brute+depth | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 48.7 |
| S3 | all (21) | plain | 90 | 0 | 10 | 1.0 | 0.20 | 5 | 2.5 |
| S3 | cold start (1) | plain | 100 | 0 | 0 | 1.0 | 0.16 | 0 | 2.5 |
| S3 | all (21) | depth-check | 90 | 0 | 10 | 1.2 | 0.24 | 5 | 2.6 |
| S3 | cold start (1) | depth-check | 100 | 0 | 0 | 1.2 | 0.17 | 0 | 2.7 |
| S3 | cold start (1) | brute+depth | 100 | 0 | 0 | 1.1 | 0.14 | 0 | 37.1 |
| **All** | all (63) | plain | 78 | 8 | 14 | 1.0 | 0.26 | 11 | 2.4 |
| **All** | cold start (3) | plain | 67 | 33 | 0 | 1.0 | 0.16 | 0 | 2.5 |
| **All** | all (63) | depth-check | 81 | 3 | 16 | 1.2 | 0.27 | 11 | 2.4 |
| **All** | cold start (3) | depth-check | 67 | 33 | 0 | 1.2 | 0.17 | 0 | 2.7 |
| **All** | cold start (3) | brute+depth | 100 | 0 | 0 | 0.6 | 0.14 | 0 | 38.5 |

Wrong pose = a pose was returned but it is outside the success threshold (the harmful case).
Refused = no pose returned (too few inliers, or rejected by the depth check). Medians count refusals as infinite.
plain = best of the top-k candidates by PnP inliers. depth-check = best by depth consistency, rejected below the threshold.
Retrieval-only = take the top-1 keyframe's pose as the answer (no matching, no PnP).
Simulation has no sensor noise and exact keyframe poses, so these numbers are an upper bound.
