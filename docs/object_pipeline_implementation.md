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

**Status:** implemented; requires re-recorded instance sessions for end-to-end evaluation.

Run:

```bash
.venv/bin/python scripts/run_joint_object_pipeline.py --ref S1 --query S2 S3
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
graph_S2.json
stability_S1_S2.npz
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

## Current evaluation boundary

The existing `sessions/S1`, `S1b`, `S2` and `S3` folders contain RGB and depth but no recorded instance
images. Therefore the code is implemented and unit-tested, but honest end-to-end object metrics require
re-recording those sessions. The legacy RGB-D mapping, relocalisation and geometric change results remain
available and are not overwritten.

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
