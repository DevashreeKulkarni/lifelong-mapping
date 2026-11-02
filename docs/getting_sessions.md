# Getting and checking the sessions

This guide gets the four recorded Habitat sessions onto your machine and confirms they are intact. It takes about 15 minutes, most of it downloading. **You do not need Habitat or conda for this.** Only component A (the simulator) needs them.

If anything here fails, paste the full output in the group chat.

## 1. Accept the invite and log in to GitHub

1. Accept the collaborator invite for `DevashreeKulkarni/lifelong-mapping` (email or GitHub notifications).
2. Install the GitHub CLI and log in. The repo is private, so plain `git clone` and downloads need this.

```bash
sudo apt install -y gh git          # macOS: brew install gh
gh auth login                        # GitHub.com -> HTTPS -> Yes -> Login with a web browser
```

## 2. Clone the repo

```bash
gh repo clone DevashreeKulkarni/lifelong-mapping
cd lifelong-mapping
```

## 3. Make a Python environment

A plain venv is enough. Install `uv` once if you don't have it.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # skip if uv is already installed; then open a new terminal
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
```

Check it:

```bash
python -c "import numpy, open3d, matplotlib; print('ok', open3d.__version__)"
```

## 4. Download and extract the sessions

The sessions live in the GitHub release `sessions-v1`, not in git, because they are about 450 MB.

```bash
gh release download sessions-v1
for f in sessions_*.tar.gz; do tar -xzf "$f"; done
ls sessions
```

You should see `S1  S1b  S2  S3`. The `.tar.gz` files can be deleted afterwards (`rm sessions_*.tar.gz`). Never commit them or the `sessions/` folder; `.gitignore` already blocks both.

No `gh`? Open the repo page on GitHub, click **Releases** on the right, download both `.tar.gz` files into the repo folder, then run the `for` line above.

## 5. Run the checks

```bash
for s in S1 S1b; do python scripts/check_session.py sessions/$s | tail -3; done
for s in S2 S3;  do python scripts/check_session.py sessions/$s --ref sessions/S1 | tail -9; done
```

Each takes 10 to 20 seconds. **Every session must end with `ALL CHECKS PASSED`.** For reference, these are the counts from the original recording; yours should match exactly:

| Session | Line to look for | Expected |
|---|---|---|
| S1 | `fused cloud:` | 469845 points |
| S1b | `fused cloud:` | 418872 points |
| S2 | removed `table_03`, points in box here / in ref | 0 / 1580 |
| S2 | added `indoor_plant_02`, `chair_05`, `bin_03` | 2012, 1337, 1320 |
| S3 | removed `chair_04`, points in box here / in ref | 0 / 411 |
| S3 | added `chair_01`, `table_04` | 319, 526 |
| S3 | removed `beanbag`, points in box here | 8208 (expected, see note) |

Note: the S3 beanbag box still holds points after removal because the box overlaps a cabinet, a stool and the wall. That is known and documented in `docs/component_A_report.md`, section 6.

## 6. Look at it

```bash
python scripts/plot_cloud.py S1 S2 S3
```

Open `results/figures/cloud_S1_S2_S3.png`. You should see three top-down views of the apartment in real colours, with green boxes where objects were added and red boxes where they were removed.

Each session also has a `topdown.png` showing the camera path and the change boxes.

## 7. What's in a session

```
sessions/<name>/
  rgb/000000.png ...        8-bit RGB, 640 x 480
  depth/000000.png ...      16-bit PNG, millimetres, 0 = invalid (z-depth)
  poses.npy                 (N, 4, 4) camera-to-world; camera axes OpenCV/Open3D (x right, y down, z forward)
  trajectory_tum.txt        same poses in TUM format
  intrinsics.json           fx = fy = 320, cx = 320, cy = 240
  gt_changes.json           added/removed objects with world bounding boxes
  meta.json, topdown.png
```

All sessions share one world frame (y up), so no alignment is needed between them. Ground-truth poses are exact.

Loading a frame in Python:

```python
import json, numpy as np
from PIL import Image
s = "sessions/S1"
K = json.load(open(f"{s}/intrinsics.json"))
poses = np.load(f"{s}/poses.npy")                                           # poses[i] = camera-to-world
rgb = np.asarray(Image.open(f"{s}/rgb/000000.png"))
depth_m = np.asarray(Image.open(f"{s}/depth/000000.png")).astype(np.float32) / 1000.0
```

For Open3D TSDF integration, pass `np.linalg.inv(poses[i])` as the extrinsic (Open3D wants world-to-camera) and `depth_scale=1000.0`.

## 8. Which sessions you need

- **Localisation (B):** keyframe database from S1; queries from S1b, S2 and S3. Frame 0 of each session starts a 360° look-around, good for cold-start queries.
- **Mapping and change detection (C):** S1 as the reference map; S1 vs S1b for false alarms (nothing changed); S1 vs S2 and S1 vs S3 against `gt_changes.json`.

Full details: `docs/component_A_report.md`.
