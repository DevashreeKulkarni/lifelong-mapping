# Object-aware lifelong mapping: implementation tracker

The additions below are deliberately separate. The original geometric detector remains the default,
and old sessions without instance images still work.

## Feature 1 — Habitat instance IDs

**Status:** implemented; sessions must be re-recorded.

- Config flag: `camera.record_instances` in `configs/sim.yaml`.
- Recorder output: `instance/000000.png` and `instance_map.json` per session.
- IDs are lossless 16-bit PNG values and deterministic from rigid-object handles.
- Cluster labelling uses multi-view votes and requires agreement with recorded depth.

Test recording:

```bash
<habitat-python> scripts/record_session.py --session S1 S2 --overwrite
```

Expected new files:

```text
sessions/S1/instance/000000.png
sessions/S1/instance_map.json
```

## Feature 2 — Explicit moved objects

**Status:** implemented and unit-tested.

The simulator accepts a `move` entry that keeps the same object identity:

```yaml
changes:
  move:
    - object: frl_apartment_chair_04_:0000
      position: [X, Z]
      yaw_deg: 30
```

Ground truth stores old and new boxes. The detector merges a removed and an added cluster carrying
the same instance identity into one `moved` detection. Metrics count it as one object.

## Feature 3 — Pose-uncertainty-aware decisions

**Status:** implemented and unit-tested.

- `scripts/localise.py` exports a clearly labelled heuristic uncertainty proxy.
- A session may provide `pose_uncertainty.npy` with shape `N x 2`:
  `[translation_sigma_m, rotation_sigma_deg]`.
- Change thresholds grow with translation uncertainty, rotation uncertainty and surface depth.
- Exact Habitat poses default to zero uncertainty, reproducing the old detector.

Relevant settings are grouped under the pose-uncertainty section of `configs/change.yaml`.

## Feature 4 — Object scene graph

**Status:** implemented and unit-tested.

- Nodes: instance-observed objects with centroid, observed bounding box and observation count.
- Edges: nearby-object relationships with metric displacement.
- Alignment: common object identities are matched with RANSAC and a rigid transform.
- Objects inconsistent with the dominant transform are reported as moved candidates.
- Objects present on only one side are reported as added or removed candidates.

This is a lightweight first scene graph, not a reproduction of Khronos, 3D VSG, OASIS-Map or FOCUS.

## Feature 5 — Joint relocalisation and change detection

**Status:** implemented; initial S1-to-S4 evaluation completed, with important detector limitations documented below.

Run:

```bash
.venv/bin/python scripts/run_joint_object_pipeline.py --ref S1 --query S4
```

The script performs these labelled stages:

1. Build each session's object graph.
2. Estimate the query-to-reference transform from persistent objects.
3. Treat graph outliers as possible changes.
4. Convert graph alignment residual into pose uncertainty.
5. Run geometric change detection with uncertainty-expanded thresholds.
6. Label geometric clusters with instance IDs and form `moved` detections.
7. Update and save a stability field.

Independent graph-only test:

```bash
.venv/bin/python scripts/run_joint_object_pipeline.py --ref S1 --query S2 --graph-only
```

Outputs are separated under `results/joint_object/`:

```text
graph_S1.json
graph_S4.json
stability_S1_S4.npz
summary.json
```

## Feature 6 — Stability field

**Status:** implemented and unit-tested.

The field stores Beta-style stable/change evidence in 5 cm voxels. Repeated stable evidence raises a
voxel's stability probability; changed evidence lowers it. The joint pipeline saves one inspectable
`.npz` field per session pair. It also writes a separate stability-gated persistent surface candidate;
the original TSDF is never overwritten. `max_stability_to_change` controls the conservative update gate.

## Automated tests

Run all new feature tests independently of Habitat:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The tests cover instance voting, moved association, uncertainty margins, graph alignment with a moved
outlier, stability persistence, stability-gated map updates and object-level moved precision/recall.

## S1-to-S4 evaluation (December 2026)

S1 was re-recorded with instance images, and S4 was recorded with a controlled
move of `frl_apartment_chair_04_:0000`. Both sessions contain RGB, depth and
instance data.

Ground-truth movement:
- The chair's recorded displacement is 4.463 m.
- Its instance identity is preserved across S1 and S4.

Object-graph result:
- 112 common object identities were found.
- 111 objects were used as alignment inliers.
- The moved chair was correctly reported as a moved candidate.
- Its graph-centroid displacement was 4.570 m.
- The largest centroid displacement among the other common objects was 0.217 m.

Geometric change-detection result:
- 29 clusters were detected: 28 added and 1 moved.
- Under the current object-level evaluation, true positives were 0 and
  false positives were 29.
- Precision and recall were both 0; F1 is undefined (stored as null).
- The moved chair was missed as a moved detection. Although its new-position
  cluster received the correct instance identity, it was classified as added.
- The single moved detection was an incorrect plant association.

Uncertainty and map-update caveats:
- `results/localisation/S4_pose_uncertainty.json` was not present during this
  run. The pipeline therefore used graph-derived uncertainty rather than
  per-frame localisation uncertainty.
- The pipeline produced a stability field and a persistent-surface candidate.
  Their output counts are recorded in `results/joint_object/summary.json`,
  but they have not been independently validated for geometric correctness.

The graph result is promising evidence for detecting this controlled object
move, but it is not evidence of independent cold-start relocalisation:
the current graph construction/alignment path uses Habitat ground-truth
camera poses. The geometric detector's S1-to-S4 result is currently
unsuccessful and must not be presented as a successful object-level
change-detection evaluation.

## Current evaluation boundary

The original S1, S1b, S2 and S3 recordings predate instance-image recording.
S1 has since been re-recorded with instance data, and S4 is a newly recorded
controlled-move session. Do not assume the older S1b, S2 or S3 recordings
contain instance images.

The nine unit tests passed in the last recorded test run. Static compilation
and whitespace checks also passed, including after the static-object movement
fix. These checks do not establish successful end-to-end change detection.

The legacy RGB-D mapping, relocalisation and geometric change results remain
available and are not overwritten. Generated evaluation artifacts under
`results/` are ignored by Git; this document should retain the reproducible
summary of the current S1-to-S4 findings.

## Literature verification and safe claim

The mentor's two proposed gaps should not be claimed broadly without qualification:

- [Khronos (RSS 2024)](https://www.roboticsproceedings.org/rss20/p081.pdf) already presents unified
  spatio-temporal metric-semantic SLAM, so “localisation and change have never been handled together” is false.
- [3D VSG (ICRA 2023)](https://arxiv.org/abs/2209.07896) models and predicts object/scene variability;
  it is not primarily a cold-start relocalisation method.
- [Lost & Found (RA-L 2025)](https://behretj.github.io/LostAndFound/) updates a scene graph from tracked
  egocentric interactions and available device poses; it does not solve this project's exact cold-start problem.
- [OASIS-Map (2026)](https://arxiv.org/abs/2607.14899) already detects object-level changes and associates
  objects across revisits using dense patch-level semantic correspondence, so object association itself is not new.
- [FOCUS (2026)](https://arxiv.org/abs/2610.05639) is explicitly uncertainty-aware and maintains
  PERSISTED/REPLACED/REMOVED object beliefs, so pose/change uncertainty alone is not a safe novelty claim.

A narrower project claim is defensible: **a lightweight, CPU-oriented prototype that uses Habitat instance
supervision to couple cold-start object-graph alignment with RGB-D visibility-based change detection, explicitly
propagating alignment residual into conservative change thresholds.** Even this should be presented as the
project's evaluated combination, not as proof that no prior system combines related ideas.
