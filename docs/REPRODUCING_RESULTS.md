# Reproducing the Results

This guide collects the setup notes and exact experiment entry points for the final evaluation of **Lifelong Mapping with Stability-Aware Relocalisation and Change Detection**.

The quantitative results and parameter values are reported in the final report, particularly Section 4 (experimental setup), Section 5 (results), Appendix A (hyperparameters), Appendix B (per-session relocalisation and reproduction commands) and Appendix C (RealSense local-feature comparison).

## Environments

The project intentionally separates the Habitat-Sim recording environment from the processing/localisation environment:

| Environment | Python | Purpose | Manifest |
|---|---:|---|---|
| Habitat | 3.9 | Simulator setup and recording new Habitat sessions | `environment.yml`, `requirements.txt` |
| Processing/localisation | 3.11 | Replaying sessions, TSDF mapping, change detection, relocalisation, RealSense experiments and tests | `pyproject.toml`, `requirements-loc.txt` |

Use Ubuntu and install the system packages required by Habitat-Sim and Git LFS:

```bash
sudo apt update
sudo apt install -y libopengl0 libgl1 libegl1 libglx-mesa0 git-lfs
git lfs install
```

### Habitat environment (recording only)

```bash
conda env create -f environment.yml
conda activate lifelong
uv pip install --python "$(which python)" -r requirements.txt

python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path data/
python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset --data-path data/
python scripts/smoke_test.py

conda deactivate
```

### Processing/localisation environment

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-loc.txt
```

Do not combine these environments. If you only need to run experiments on the already-recorded sessions, use the processing/localisation environment and the session assets described below; you do not need to record new Habitat sessions.

## Data required

The repository does not track the full Habitat datasets or recorded RGB-D sessions. Before running experiments, follow [`getting_sessions.md`](getting_sessions.md) for the expected session files and local folder layout.

- **Simulation:** Habitat test scenes and ReplicaCAD (`apt_0`) are needed when recording or rebuilding simulator sessions. The dataset download commands above place them under `data/`.
- **RealSense:** the real mapping and alignment runners need the recorded D455 RGB-D sessions. The capture workflow also records synchronised IMU measurements in `imu.json`; use the complete session assets expected by the scripts rather than RGB-D-only frames when reproducing the refined capture pipeline.
- Keep downloaded datasets, raw recordings, model caches and generated intermediates out of Git unless a separate data-release policy has been established.

## Commands from the final report

Run all commands from the repository root with the processing/localisation environment active.

### 1. End-to-end simulation evaluation

```bash
python scripts/run_all.py
```

Runs the simulation checks, mapping, change detection and relocalisation. The final report estimates about 10 minutes on a laptop CPU after setup and data provisioning.

### 2. Object-level scene graph and moved-object experiment

```bash
python scripts/run_joint_object_pipeline.py --ref S1 --query S4
```

This is the controlled S4 moved-chair experiment. The simulator moves the chair by 4.463 m. The graph estimates 4.570 m; the consistency filter reduces 25 raw detections to one verified detection. This experiment uses simulator camera poses and instance labels.

### 3. RealSense mapping refinement and learned local features

```bash
python scripts/run_real_mapping_experiments.py --learned
```

This runs the RealSense refinement / local-feature experiment. The report compares ORB, SIFT and SuperPoint + LightGlue on 36 pairs: 24 nearby-frame pairs and 12 revisit pairs.

### 4. RealSense session relocalisation

```bash
python scripts/relocalise_real.py --ref RS1 --query RS2
```

This evaluates the RS1 reference against the RS2 query session. RS1/RS2 is an unchanged control pair; the final report records six false-positive change clusters for this pair. These detections should not be presented as true environmental changes.

### 5. Unit tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Runs the unit tests for the object stage, including the small-displacement association case discussed in the report.

## Reported metrics to compare against

### Relocalisation (63 simulated queries)

| Method | Success | Accepted wrong pose | Refused |
|---|---:|---:|---:|
| Top-5 retrieval + PnP | 78% | 8% | 14% |
| Top-5 retrieval + PnP + depth check | 81% | 3% | 16% |

The depth check accepts the highest-consistency candidate only when `c >= 0.80`; a candidate also needs at least 15 PnP inliers. Correct pose means translation error no more than 10 cm and rotation error no more than 5°.

### Geometric change detection

| Session pair | Detections | True positives | False positives |
|---|---:|---:|---:|
| S1 vs S1b (unchanged simulation control) | 0 | 0 | 0 |
| S1 vs S2 | 4 | 4 | 0 |
| S1 vs S3 | 4 | 4 | 0 |
| RS1 vs RS2 (unchanged RealSense control) | 6 | 0 | 6 |

### RealSense mesh self-consistency

| Session | Map | Median absolute depth error | P90 absolute depth error | Coverage |
|---|---|---:|---:|---:|
| RS1 | Original | 2.23 cm | 6.37 cm | 98.5% |
| RS1 | Refined | 1.41 cm | 4.68 cm | 97.3% |
| RS2 | Original | 2.07 cm | 13.46 cm | 97.3% |
| RS2 | Refined | 1.55 cm | 5.63 cm | 96.3% |

These are raycast-to-recorded-depth consistency measurements. They are not absolute ground-truth map errors.

### Local features on RealSense data

| Method | Nearby-pair success | Revisit success | Median ICP translation difference | CPU time per pair |
|---|---:|---:|---:|---:|
| ORB | 100% | 58.3% | 2.16 cm | 0.13 s |
| SIFT | 100% | 66.7% | 1.78 cm | 0.13 s |
| SuperPoint + LightGlue | 100% | 100% | 2.28 cm | 1.55 s |

A pair counts as successful with at least 15 PnP inliers. Learned matching succeeds on all 12 revisit pairs but uses about 12 times the CPU time of SIFT.

## Main fixed thresholds

| Quantity | Value |
|---|---:|
| Correct relocalisation tolerance | 10 cm and 5° |
| Minimum PnP inliers | 15 |
| Depth consistency threshold | 0.80 |
| Free-space evidence | At least 3 views |
| Decisive-view agreement | At least 80% |
| Simulation free-space margin | 4 cm |
| Change cluster grid | 5 cm |
| Graph inlier distance | 0.20 m |
| Moved-object minimum displacement | 0.35 m |
| Stability voxel size | 5 cm |
| Map-update stability gate | At most 0.45 |
| Simulation TSDF voxel size | 2 cm |
| RealSense TSDF voxel size | 1.5 cm |

The simulation thresholds were tuned on S2 and then held fixed for S3 and S4.

## Important interpretation notes

1. The simulator uses exact camera poses and noise-free depth; simulation scores should be read as controlled benchmark results, not as real-world performance guarantees.
2. A depth-only consistency check can miss a translation parallel to a flat wall. The report records a 68 cm translation error with a consistency score of 1.00 for S1b frame 140.
3. The RS1/RS2 control has six false clusters around walls, glass and furniture boundaries. The experiment does not isolate alignment error from depth noise.
4. The moved-object graph result is one simulated, controlled move using true poses and instance labels. It has not yet been validated with estimated poses, learned instance segmentation or multiple real objects.
5. The selective stability update has not been validated over a long sequence of real revisits, and the current update result has not been geometrically evaluated over multiple sessions.

For the full method, tables, plots and discussion, see [`FINAL_REPORT.pdf`](FINAL_REPORT.pdf). The final presentation is available at [`FINAL_PRESENTATION.pdf`](FINAL_PRESENTATION.pdf).
