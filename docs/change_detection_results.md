# Change detection vs S1 (simulation)

| Pair | Detections | Correct | False | GT changes | Found | Precision | Recall | F1 | Recall small | Recall medium | Recall large |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 vs S1b (control) | 0 | - | 0 (false alarms) | 0 | - | - | - | - | - | - | - |
| S1 vs S2 | 4 | 4 | 0 | 4 | 4 | 1.00 | 1.00 | 1.00 | 1/1 | 1/1 | 2/2 |
| S1 vs S3 | 3 | 3 | 0 | 4 | 3 | 1.00 | 0.75 | 0.86 | 1/1 | 1/2 | 1/1 |

A detection is correct if its type matches and its centroid lies inside a ground-truth box grown by 10 cm. Size = largest side of the GT box: small < 0.7 m, medium 0.7-1.2 m, large > 1.2 m. Simulation has no sensor noise, so these numbers are an upper bound.

Settings: surface=tsdf, voxel_size=0.02, depth_max=6.0, weight_threshold=3.0, tsdf_every=2, block_count=10000, vis_every=2, free_margin=0.04, occ_tol=0.03, min_free=3, min_ratio=0.8, self_filter=True, self_min_occ=2, self_max_free_ratio=0.1, cluster_voxel=0.05, dilate=1, min_cluster_points=150, min_cluster_extent=0.1, match_margin=0.1
