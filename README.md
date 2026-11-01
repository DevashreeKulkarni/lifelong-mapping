# Lifelong Mapping with Stability-Aware Relocalisation and Change Detection

Mobile Robotics course project (Points in the Cloud).

A multi-session mapping pipeline: each new session relocalises in the previous map from a cold start,
detects what changed, and updates the map instead of rebuilding it. Mid submission uses the Habitat
simulator; the final adds a real-world RealSense D455 experiment.

## Layout

```
configs/sim.yaml    Scene, camera, trajectory and per-session changes (component A)
scripts/            Entry points (smoke_test.py, record_session.py, check_session.py, run_all.py)
src/lifelong/
  sim/              Component A: Habitat setup, trajectories, object changes, GT
  mapping/          Component C: TSDF fusion (Open3D VoxelBlockGrid)
  change/           Component C: voxel differencing, clustering, metrics
  localisation/     Component B: SALAD retrieval, SuperPoint/SuperGlue, PnP, ICP
  common/           Shared pose conventions and I/O
data/               Habitat datasets (not in git)
sessions/           Recorded sessions (not in git)
results/            Tables and figures (not in git, except results/figures/)
```

## Setup (Ubuntu)

habitat-sim is installed from conda (prebuilt, Python 3.9); everything else with uv inside the same env.

```bash
sudo apt install -y libopengl0 libgl1 libegl1 libglx-mesa0 git-lfs   # needed by habitat-sim on Ubuntu
git lfs install
conda env create -f environment.yml
conda activate lifelong
uv pip install --python "$(which python)" -r requirements.txt
uv pip install --python "$(which python)" -e .

python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path data/
python -m habitat_sim.utils.datasets_download --uids habitat_example_objects --data-path data/
python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset --data-path data/
python scripts/smoke_test.py
```

No NVIDIA GPU? Keep `gpu_device_id: -1` in `configs/sim.yaml` (it stops habitat-sim asking for a CUDA device).

## Recording sessions (component A)

```bash
python scripts/record_session.py --list                    # scene objects and templates, to choose changes
python scripts/record_session.py --session S1 S1b          # or --all; --overwrite to redo
python scripts/check_session.py sessions/S1                # sanity checks, writes check_cloud.ply
python scripts/check_session.py sessions/S2 --ref sessions/S1
```

Changes for S2 and S3 are set in `configs/sim.yaml` under `sessions:` and are always relative to the base scene (S1).

## Session folder format (shared contract)

```
sessions/<name>/
  rgb/000000.png ...        8-bit RGB
  depth/000000.png ...      16-bit PNG, millimetres, 0 = invalid (z-depth)
  poses.npy                 (N, 4, 4) camera-to-world; camera axes OpenCV/Open3D (x right, y down, z forward)
  trajectory_tum.txt        same poses in TUM format (timestamp tx ty tz qx qy qz qw)
  intrinsics.json           {"width", "height", "fx", "fy", "cx", "cy"}
  gt_changes.json           list of {"object", "type": "added"|"removed", "bbox_min", "bbox_max", "center"}
  meta.json                 seed, scene, changes, camera settings
  topdown.png               trajectory and GT change boxes on the navmesh
```

World frame: Habitat world (y up), shared by all sessions, so sessions need no alignment for the mid evaluation.
Habitat cameras look down -z with y up; poses are converted to the OpenCV/Open3D camera convention once, when saved.
Sessions: S1 (reference), S1b (control, no change), S2 and S3 (changed).

## Workflow

- `main` always runs. Work on a branch per component (`sim/...`, `mapping/...`, `loc/...`) and merge by pull request.
- Never commit datasets, sessions or large outputs. Share sessions through the team drive.
