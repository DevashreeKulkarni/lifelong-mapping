# Lifelong Mapping with Stability-Aware Relocalisation and Change Detection

**Points in the Cloud** · Mobile Robotics, Monsoon 2026

This repository contains the implementation, experiments, configurations and supporting material for our RGB-D lifelong-mapping project. The system takes a reference map and a later RGB-D session, relocalises the camera from a cold start, detects environmental changes, and selectively writes verified changes to a new map.

**Final deliverables:** [Final project report](docs/FINAL_REPORT.pdf) · [Final presentation](docs/FINAL_PRESENTATION.pdf) · [Reproducing the results](docs/REPRODUCING_RESULTS.md)

## Project at a glance

Indoor scenes change over time: furniture is moved, objects are added or removed, and a previously useful map becomes stale. Our pipeline is designed to maintain a persistent map across sessions rather than rebuilding it on every visit. A new session begins without an initial pose estimate. The system first aligns it to the reference map, then looks for changes, and only updates regions supported by verified detections.

The final pipeline combines:

1. **Session mapping:** RTAB-Map visual tracking, RGB-D TSDF fusion, and a RealSense D455 capture workflow with synchronised IMU gravity alignment, ArUco landmark constraints and floor-plane levelling.
2. **Cold-start relocalisation:** SALAD top-5 place retrieval, SuperPoint/LightGlue local matching, EPnP-RANSAC pose estimation, Levenberg-Marquardt refinement and a depth-consistency accept/refuse check.
3. **Geometric change detection:** TSDF self-consistency filtering, multi-view free-space evidence, uncertainty-aware margins and clustering.
4. **Object-level verification:** a scene graph with RANSAC alignment, stable anchors, moved-object association and graph-consistency filtering. The evaluated object-level experiment is simulation-only and uses simulator instance labels and true poses.
5. **Selective map maintenance:** verified detection boxes gate the update, while a per-voxel Beta stability field resists changes to repeatedly consistent geometry. Updates are written to a new map; the reference map is kept unchanged.

See the [final report](docs/FINAL_REPORT.pdf), especially Sections 3–6, for the full method and implementation details.

## Final evaluation snapshot

The figures below are the results reported in the final report. Simulation and real-world results are deliberately kept separate because the simulated data uses exact poses and noise-free depth, while the RealSense sessions do not have independent ground-truth trajectories.

| Component | Final result | Evaluation context |
|---|---|---|
| Cold-start relocalisation | Across 63 simulated queries, adding the depth check raises success from **78% to 81%** and reduces accepted wrong poses from **8% to 3%**. Refusals rise from 14% to 16%. | ReplicaCAD simulation; a correct pose is within 10 cm and 5°. |
| Geometric change detection | **8/8** logged simulated changes found, with no false positives; the unchanged S1/S1b control produces no detections. | S1–S2 and S1–S3 use simulator ground-truth poses. |
| RealSense change control | **6 false-positive clusters** on the unchanged RS1/RS2 pair. | No independent ground-truth trajectory or written real-scene change log was available for this pair. |
| Moved-object filtering | The graph filter reduces **25 raw detections to 1 verified moved chair**; precision and recall are both 1.00 for this controlled test. | One simulated move; uses true poses and simulator instance labels. |
| RealSense map refinement | Median raycast-to-recorded-depth error falls from 2.23 to 1.41 cm on RS1 (**36.6%**) and from 2.07 to 1.55 cm on RS2 (**25.0%**). | This is self-consistency, not absolute map accuracy. Coverage decreases by about one percentage point. |

The relocaliser still has a known failure mode: motion parallel to a flat wall can preserve depth along the viewing rays. The map-update stability gate has not yet been validated over many real revisits. These limitations are part of the final result, not omitted edge cases.

## Repository layout

```text
configs/                 Experiment and detector configuration
scripts/                 End-to-end runners and component scripts
src/lifelong/            Simulation, mapping, change and localisation modules
tests/                   Unit tests
tools/                   Supporting tools
 docs/                    Component notes, setup/data guidance and final deliverables
 output/                  Generated outputs (see .gitignore)
 results/figures/         Committed result visualisations
 environment.yml          Habitat/recording environment
 pyproject.toml           Python project configuration
 requirements*.txt        Additional dependency sets
```

The repository also contains the existing component guides, including `docs/getting_sessions.md`, `docs/localisation.md`, `docs/change_detection.md` and `docs/RESULTS.md`. Keep those component-level notes alongside the final report and reproduction guide.

## Setup

The project uses two Python environments because Habitat-Sim and the rest of the processing stack have different requirements:

- **Habitat environment (Python 3.9):** for simulator/session recording.
- **Processing environment (Python 3.11 with `uv`):** for replay, mapping, change detection, relocalisation and evaluation. Teammates using already-recorded sessions do not need to record new Habitat sessions.

The commands below follow the project setup and dependency manifests. Run them from the repository root on Ubuntu.

### 1. System packages

```bash
sudo apt update
sudo apt install -y libopengl0 libgl1 libegl1 libglx-mesa0 git-lfs
git lfs install
```

### 2. Habitat-Sim environment (only when recording simulator sessions)

```bash
conda env create -f environment.yml
conda activate lifelong
uv pip install --python "$(which python)" -r requirements.txt

python -m habitat_sim.utils.datasets_download --uids habitat_test_scenes --data-path data/
python -m habitat_sim.utils.datasets_download --uids replica_cad_dataset --data-path data/
python scripts/smoke_test.py

conda deactivate
```

### 3. Processing/localisation environment

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements.txt -r requirements-loc.txt
```

Use the checked-in `pyproject.toml`, `requirements.txt`, `requirements-loc.txt` and `environment.yml` as the source of truth for dependency versions. Do not merge the Habitat and processing environments.

### 4. Session data

Large datasets and recorded sessions are not stored in the Git repository. Follow [`docs/getting_sessions.md`](docs/getting_sessions.md) for the expected local session assets and directory layout before running the full experiments. In particular:

- The Habitat runs require the Habitat test scenes and ReplicaCAD dataset.
- The RealSense experiments require the recorded D455 sessions (RS1/RS2, and any additional RS0–RS4 data used in the experiment) with the associated RGB-D and synchronised IMU data.
- Do not commit raw recordings, downloaded datasets, model caches or generated intermediate files unless the project explicitly intends to version them. Keep the repository's ignore rules in place.

## Reproducing the final results

Activate the **processing/localisation** environment and run commands from the repository root. These are the reproduction commands listed in Appendix B of the final report.

### Main simulation pipeline

```bash
python scripts/run_all.py
```

Runs the simulated checks, map construction, change detection and relocalisation evaluation. The final report estimates approximately **10 minutes on a laptop CPU**, excluding environment and dataset setup.

### Object-level moved-object experiment

```bash
python scripts/run_joint_object_pipeline.py --ref S1 --query S4
```

Runs the object scene-graph pipeline for the S1 reference and S4 moved-object session. The reported controlled test moves one chair by 4.463 m; the graph estimates 4.570 m and filters 24 of 25 raw detections.

### RealSense mapping and local-feature comparison

```bash
python scripts/run_real_mapping_experiments.py --learned
```

Runs the RealSense mapping refinement and learned local-feature experiment. The final report compares ORB, SIFT and SuperPoint + LightGlue on 36 image pairs (24 nearby pairs and 12 revisits).

### RealSense session alignment / change-control pair

```bash
python scripts/relocalise_real.py --ref RS1 --query RS2
```

Runs relocalisation for the RS1 reference and RS2 query sessions. The RS1/RS2 pair is an unchanged control and currently produces six false-positive change clusters; this is an important reported limitation.

### Unit tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Runs the unit tests, including the moved-object association case described in the report.

For the full quantitative definitions, thresholds and per-session relocalisation breakdown, consult Appendix A and Appendix B of the [final report](docs/FINAL_REPORT.pdf). The principal thresholds are: at least 15 PnP inliers, depth consistency `c >= 0.80`, correct-pose tolerance of 10 cm and 5°, at least three free-space views with at least 80% agreement, a 5 cm change-clustering grid, a 0.20 m graph inlier distance, a 0.35 m moved-object displacement threshold, and a stability update gate of at most 0.45.

## Interpretation and known limitations

- The simulation uses noise-free depth and exact simulator poses. Its change-detection and relocalisation numbers are not a direct claim of equivalent real-world performance.
- Depth verification can accept a bad pose when the camera slides parallel to a flat wall; the report documents a 68 cm error with a consistency score of 1.00.
- The unchanged RS1/RS2 RealSense control produces six false-positive clusters. The experiment does not separate alignment error from sensor-depth noise.
- The object graph result is one controlled simulated move using ground-truth poses and instance labels. It is not yet validated with estimated poses or learned instance segmentation.
- The stability field and selective map update need evaluation over multiple revisits with logged real changes. The current map-update output has not been geometrically validated over a long sequence.
- The RealSense mesh metric is raycast-to-recorded-depth consistency, not absolute map accuracy.

These qualifications are important when comparing the simulation and RealSense results or interpreting the project as a deployable lifelong-mapping system.

## Final project material

- [Final report (PDF)](docs/FINAL_REPORT.pdf)
- [Final presentation (PDF)](docs/FINAL_PRESENTATION.pdf)
- [Reproduction guide](docs/REPRODUCING_RESULTS.md)
