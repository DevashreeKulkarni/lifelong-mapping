# Lifelong Mapping with Stability-Aware Relocalisation and Change Detection

Mobile Robotics course project.

A multi-session mapping pipeline: each new session relocalises in the previous map from a cold start, detects what
changed, and updates the map instead of rebuilding it. The mid submission runs entirely in the Habitat simulator
(ReplicaCAD apartment `apt_0`); the final adds a real-world RealSense D455 experiment.

The optional object-aware extension (instance IDs, explicit moved objects, graph alignment, pose uncertainty and
a stability field) is tracked separately in `docs/object_pipeline_implementation.md`.

## Status (mid submission, simulation)

| Part | What it does | Result | Docs |
|---|---|---|---|
| Simulator + sessions | 4 Habitat sessions (S1 reference, S1b no change, S2/S3 changed) with exact GT poses and GT changes | all session checks pass | `docs/component_A_report.md` |
| Mapping | TSDF fusion (Open3D VoxelBlockGrid), mesh + top-down per session | `results/figures/map_*.png` | `src/lifelong/mapping/tsdf.py` |
| Change detection | TSDF surfaces + self-consistency filter + see-through test + clustering | 8/8 changes found, 0 false alarms | `docs/change_detection.md` |
| Relocalisation | SALAD retrieval + SuperPoint/LightGlue + PnP + depth check | 81% within 10 cm / 5°, 3% wrong poses, 3/3 cold starts | `docs/localisation.md` |
| Backend | `scripts/run_all.py` runs everything and writes a report | ~10 min on a laptop CPU | `docs/RESULTS.md` |

Simulation has no sensor noise and exact poses, so all numbers are an upper bound.

## Layout

```
configs/
  sim.yaml            scene, camera, trajectory and per-session object changes (component A)
  change.yaml         change detection settings (frozen)
scripts/
  run_all.py          whole simulation backend: check, maps, changes, localise, report
  record_session.py   record sessions in Habitat            check_session.py   sanity checks per session
  build_tsdf.py       TSDF mesh + top-down per session      detect_changes.py  change detection + metrics
  localise.py         cold-start relocalisation + metrics   plot_cloud.py      coloured top-down cloud figure
  smoke_test.py       render one Habitat frame
  run_rtabmap.py, record_realsense.py   real-sensor pipeline (final submission; not used for the mid)
src/lifelong/
  sim/                Habitat setup, trajectories, object changes + GT
  mapping/            TSDF fusion
  change/             change detection
  localisation/       retrieval, matching, PnP, depth check
  common/             pose conventions
docs/                 reports, results, guides
data/, sessions/      Habitat datasets and recorded sessions (not in git)
results/              outputs (not in git, except results/figures/)
```

## Setup (Ubuntu)

Two Python environments: a conda env with Habitat (Python 3.9) used only for recording sessions, and a uv venv
(Python 3.11) for everything else. Teammates who only use the recorded sessions need just the venv; see
`docs/getting_sessions.md`.

```bash
# system libraries habitat-sim needs, and git-lfs for the datasets
sudo apt install -y libopengl0 libgl1 libegl1 libglx-mesa0 git-lfs
git lfs install

# 1. Habitat env (recording only)
conda env create -f environment.yml
conda activate lifelong
uv pip install --python "$(which python)" -r requirements.txt
python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path data/
python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset --data-path data/
python scripts/smoke_test.py
conda deactivate

# 2. Project venv (maps, change detection, localisation)
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-loc.txt
```

No NVIDIA GPU? Keep `gpu_device_id: -1` in `configs/sim.yaml` (it stops habitat-sim asking for a CUDA device);
localisation runs on CPU.

## Sessions

Recorded sessions are shared as the GitHub release `sessions-v1`, never committed:

```bash
gh release download sessions-v1 && for f in sessions_*.tar.gz; do tar -xzf "$f"; done
```

Or record them yourself (Habitat env, about 6 minutes for all four):

```bash
conda activate lifelong
python scripts/record_session.py --all --overwrite
```

Session folder format:

```
sessions/<name>/
  rgb/000000.png ...        8-bit RGB, 640 x 480, 90° HFOV
  depth/000000.png ...      16-bit PNG, millimetres, 0 = invalid (z-depth)
  poses.npy                 (N, 4, 4) camera-to-world; camera axes OpenCV/Open3D (x right, y down, z forward)
  trajectory_tum.txt        same poses in TUM format
  intrinsics.json           fx = fy = 320, cx = 320, cy = 240
  gt_changes.json           added/removed objects with world bounding boxes
  meta.json, topdown.png
```

All sessions share one world frame (Habitat world, y up), so no alignment is needed between them.

## Run everything (simulation backend)

```bash
source .venv/bin/activate
python scripts/run_all.py            # check, TSDF maps, change detection, localisation, report (~10 min)
python scripts/run_all.py --quick    # short demo (~3 min)
python scripts/run_all.py --record   # also re-record the sessions first (uses the Habitat env)
```

Results: `results/REPORT.md` (committed copy: `docs/RESULTS.md`), figures in `results/figures/`, logs in
`results/logs/`.

## Docs

- `docs/component_A_report.md`: simulator, sensor, trajectories, sessions, checks, known issues
- `docs/change_detection.md`, `docs/localisation.md`: method, results, failure cases
- `docs/RESULTS.md`: full results tables from the last `run_all.py`
- `docs/getting_sessions.md`: setup guide for teammates

## Workflow

- `main` always runs. Work on a branch per component and merge by pull request.
- Never commit datasets, sessions or large outputs.
- Known issue: `build_tsdf.py` pre-allocates about 4 GB per TSDF and keeps the previous grid alive when given several
  sessions at once; `run_all.py` calls it once per session.
