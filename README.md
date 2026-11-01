# Lifelong Mapping with Stability-Aware Relocalisation and Change Detection

Mobile Robotics course project (Points in the Cloud).

A multi-session mapping pipeline: each new session relocalises in the previous map from a cold start,
detects what changed, and updates the map instead of rebuilding it. Mid submission uses the Habitat
simulator; the final adds a real-world RealSense D455 experiment.

## Layout

```
configs/            YAML configs (scenes, sensor spec, thresholds)
scripts/            Entry points (smoke_test.py, record_session.py, run_all.py)
src/lifelong/
  sim/              Component A: Habitat setup, trajectories, session recording, GT changes
  mapping/          Component C: TSDF fusion (Open3D VoxelBlockGrid)
  change/           Component C: voxel differencing, clustering, metrics
  localisation/     Component B: SALAD retrieval, SuperPoint/SuperGlue, PnP, ICP
  common/           Shared I/O, pose conventions, intrinsics
data/               Habitat datasets (not in git)
sessions/           Recorded sessions (not in git)
results/            Tables and figures (not in git, except results/figures/)
```

## Setup (Ubuntu)

habitat-sim is installed from conda (prebuilt); everything else with uv inside the same env.

```bash
sudo apt install -y libopengl0 libgl1 libegl1 libglx-mesa0 git-lfs   # needed by habitat-sim on Ubuntu
conda env create -f environment.yml
conda activate lifelong
uv pip install --python "$(which python)" -r requirements.txt

python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes habitat_example_objects replica_cad_dataset --data-path data/
python scripts/smoke_test.py
```

## Session folder format (shared contract)

```
sessions/<name>/
  rgb/000000.png ...        8-bit RGB
  depth/000000.png ...      16-bit PNG, millimetres, 0 = invalid
  poses.npy                 (N, 4, 4) camera-to-world, Open3D convention (x right, y down, z forward)
  intrinsics.json           {"width", "height", "fx", "fy", "cx", "cy"}
  gt_changes.json           list of {"object", "type": "added"|"removed", "bbox_min", "bbox_max"}
```

Habitat cameras use y up and look down -z; poses are converted to the Open3D convention once, when saved.
All sessions share one world frame. Sessions: S1 (reference), S1b (control, no change), S2 and S3 (changed).

## Workflow

- `main` always runs. Work on a branch per component (`sim/...`, `mapping/...`, `loc/...`) and merge by pull request.
- Never commit datasets, sessions or large outputs. Share sessions through the team drive.
