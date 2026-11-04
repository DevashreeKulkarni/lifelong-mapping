# Relocalisation in S1 (simulation, ground-truth poses)

Keyframes: every 3 frames of S1 (170). Top-k = 5, min inliers = 15, depth check: consistency >= 0.8. Success = within 10 cm and 5 deg. Device: cpu.

| Session | Queries | Method | Success % | Wrong pose % | Refused % | Median t err (cm) | Median R err (deg) | Retrieval-only success % | Median time (s) |
|---|---|---|---|---|---|---|---|---|---|
| S1b | all (21) | plain | 71 | 14 | 14 | 1.0 | 0.33 | 14 | 2.5 |
| S1b | cold start (1) | plain | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 2.2 |
| S1b | all (21) | depth-check | 76 | 10 | 14 | 1.1 | 0.25 | 14 | 2.8 |
| S1b | cold start (1) | depth-check | 0 | 100 | 0 | 10.2 | 1.19 | 0 | 2.2 |
| S1b | cold start (1) | brute+depth | 100 | 0 | 0 | 0.6 | 0.16 | 0 | 48.9 |
| S2 | all (21) | plain | 71 | 10 | 19 | 1.4 | 0.28 | 14 | 2.7 |
| S2 | cold start (1) | plain | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 3.6 |
| S2 | all (21) | depth-check | 76 | 0 | 24 | 1.8 | 0.36 | 14 | 2.9 |
| S2 | cold start (1) | depth-check | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 4.0 |
| S2 | cold start (1) | brute+depth | 100 | 0 | 0 | 0.4 | 0.09 | 0 | 63.8 |
| S3 | all (21) | plain | 86 | 5 | 10 | 0.9 | 0.21 | 14 | 2.4 |
| S3 | cold start (1) | plain | 100 | 0 | 0 | 1.3 | 0.31 | 0 | 2.6 |
| S3 | all (21) | depth-check | 86 | 0 | 14 | 0.9 | 0.14 | 14 | 2.4 |
| S3 | cold start (1) | depth-check | 100 | 0 | 0 | 1.3 | 0.31 | 0 | 2.9 |
| S3 | cold start (1) | brute+depth | 100 | 0 | 0 | 2.0 | 0.50 | 0 | 56.8 |
| **All** | all (63) | plain | 76 | 10 | 14 | 1.0 | 0.25 | 14 | 2.5 |
| **All** | cold start (3) | plain | 67 | 33 | 0 | 1.3 | 0.31 | 0 | 2.6 |
| **All** | all (63) | depth-check | 79 | 3 | 17 | 1.1 | 0.25 | 14 | 2.7 |
| **All** | cold start (3) | depth-check | 67 | 33 | 0 | 1.3 | 0.31 | 0 | 2.9 |
| **All** | cold start (3) | brute+depth | 100 | 0 | 0 | 0.6 | 0.16 | 0 | 56.8 |

Wrong pose = a pose was returned but it is outside the success threshold (the harmful case).
Refused = no pose returned (too few inliers, or rejected by the depth check). Medians count refusals as infinite.
plain = best of the top-k candidates by PnP inliers. depth-check = best by depth consistency, rejected below the threshold.
Retrieval-only = take the top-1 keyframe's pose as the answer (no matching, no PnP).
Simulation has no sensor noise and exact keyframe poses, so these numbers are an upper bound.
