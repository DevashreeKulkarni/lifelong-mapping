"""Record Habitat sessions into the shared session-folder format.

  python scripts/record_session.py --list                 # objects in the scene + templates you can add
  python scripts/record_session.py --session S1 S1b       # record specific sessions
  python scripts/record_session.py --all                  # every session in configs/sim.yaml

Each session folder gets:
  rgb/000000.png, depth/000000.png (uint16 mm), poses.npy (N,4,4 camera-to-world, OpenCV/Open3D camera),
  instance/000000.png (uint16 object IDs), instance_map.json,
  trajectory_tum.txt, intrinsics.json, gt_changes.json, meta.json, topdown.png
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import habitat_sim  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

from lifelong.common.poses import habitat_c2w, to_opencv_cam  # noqa: E402
from lifelong.sim import habitat_env as henv  # noqa: E402
from lifelong.sim.scene_changes import apply_changes  # noqa: E402
from lifelong.sim.trajectory import generate  # noqa: E402

FPS = 10.0  # nominal frame rate for TUM timestamps


def topdown(sim, frames, gt, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    pf = sim.pathfinder
    mpp = 0.05
    floor_y = float(frames[0][0][1])
    td = pf.get_topdown_view(mpp, floor_y)
    lo, _ = pf.get_bounds()
    x0, z0 = float(lo[0]), float(lo[2])
    ext = (x0, x0 + td.shape[1] * mpp, z0 + td.shape[0] * mpp, z0)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(td, cmap="Greys", alpha=0.35, extent=ext)
    xy = np.array([[p[0], p[2]] for p, _ in frames])
    ax.plot(xy[:, 0], xy[:, 1], "-", color="tab:blue", lw=1)
    ax.plot(xy[0, 0], xy[0, 1], "o", color="black", ms=8, label="start")
    for g in gt:
        boxes = ([(g["old_bbox_min"], g["old_bbox_max"], "tab:red"),
                  (g["new_bbox_min"], g["new_bbox_max"], "tab:green")]
                 if g["type"] == "moved" else
                 [(g["bbox_min"], g["bbox_max"], "tab:green" if g["type"] == "added" else "tab:red")])
        for bmin, bmax, colour in boxes:
            ax.add_patch(Rectangle((bmin[0], bmin[2]), bmax[0] - bmin[0], bmax[2] - bmin[2],
                                   fill=False, ec=colour, lw=2))
            ax.text(bmin[0], bmin[2], g["object"].split("_:")[0].replace("frl_apartment_", ""),
                    color=colour, fontsize=7)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_aspect("equal")
    ax.set_title(f"{title}: {len(frames)} frames (green added, red removed)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def list_scene(cfg):
    sim = henv.make_sim(cfg)
    objs = henv.scene_objects(sim)
    print(f"\n=== {len(objs)} rigid objects in {cfg['scene']} (largest first) ===")
    print(f"{'handle':<45} {'center x,y,z (m)':<24} size x,y,z (m)")
    for o in objs:
        c = ", ".join(f"{v:5.2f}" for v in o["center"])
        s = ", ".join(f"{v:4.2f}" for v in o["size"])
        print(f"{o['handle']:<45} {c:<24} {s}")
    tmpls = [os.path.basename(t).split(".")[0] for t in henv.object_templates(sim)]
    print(f"\n=== {len(tmpls)} object templates you can add ===")
    print("\n".join(sorted(set(tmpls))))
    sim.close()


def record(cfg, name, out_root, overwrite):
    scfg = cfg["sessions"][name]
    seed = int(scfg["seed"])
    out = os.path.join(out_root, name)
    if os.path.exists(out):
        if not overwrite:
            print(f"[{name}] {out} exists, skipping (use --overwrite)")
            return
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "rgb"))
    os.makedirs(os.path.join(out, "depth"))
    record_instances = bool(cfg["camera"].get("record_instances", True))
    if record_instances:
        os.makedirs(os.path.join(out, "instance"))

    t0 = time.time()
    sim = henv.make_sim(cfg)
    henv.set_all_static(sim)
    henv.recompute_navmesh(sim, cfg)  # navmesh with furniture, used to place added objects
    gt = apply_changes(sim, scfg.get("changes"), seed)
    instance_map = henv.assign_instance_ids(sim) if record_instances else {}
    henv.recompute_navmesh(sim, cfg)
    frames = generate(sim.pathfinder, cfg["trajectory"], seed)
    print(f"[{name}] seed={seed} changes={len(gt)} frames={len(frames)}")

    agent = sim.get_agent(0)
    poses = np.zeros((len(frames), 4, 4))
    tum = []
    for i, (pos, yaw) in enumerate(frames):
        st = habitat_sim.AgentState()
        st.position = pos.astype(np.float32)
        st.rotation = np.quaternion(np.cos(yaw / 2), 0.0, np.sin(yaw / 2), 0.0)
        agent.set_state(st)
        obs = sim.get_sensor_observations()

        Image.fromarray(obs["color"][..., :3]).save(os.path.join(out, "rgb", f"{i:06d}.png"))
        d = np.clip(obs["depth"] * 1000.0, 0, 65535).astype(np.uint16)
        Image.fromarray(d).save(os.path.join(out, "depth", f"{i:06d}.png"))
        if record_instances:
            # uint16 preserves every assigned ID while remaining a portable lossless PNG.
            inst = np.asarray(obs["instance"], dtype=np.uint16)
            Image.fromarray(inst).save(os.path.join(out, "instance", f"{i:06d}.png"))

        ss = agent.get_state().sensor_states["color"]
        T = to_opencv_cam(habitat_c2w(ss.position, ss.rotation))
        poses[i] = T
        q = Rotation.from_matrix(T[:3, :3]).as_quat()  # x, y, z, w
        tum.append([i / FPS, *T[:3, 3], *q])
        if i % 100 == 0:
            print(f"[{name}]   frame {i}/{len(frames)}")

    np.save(os.path.join(out, "poses.npy"), poses)
    np.savetxt(os.path.join(out, "trajectory_tum.txt"), np.array(tum), fmt="%.6f",
               header="timestamp tx ty tz qx qy qz qw (camera-to-world, OpenCV camera, Habitat world)")
    with open(os.path.join(out, "intrinsics.json"), "w") as f:
        json.dump(henv.intrinsics(cfg), f, indent=2)
    with open(os.path.join(out, "gt_changes.json"), "w") as f:
        json.dump(gt, f, indent=2)
    if record_instances:
        with open(os.path.join(out, "instance_map.json"), "w") as f:
            json.dump({str(k): v for k, v in instance_map.items()}, f, indent=2)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"session": name, "seed": seed, "scene": cfg["scene"], "scene_dataset": cfg["scene_dataset"],
                   "changes": scfg.get("changes") or {}, "num_frames": len(frames), "fps": FPS,
                   "instance_ids": record_instances,
                   "camera": cfg["camera"], "world_frame": "habitat (y up)",
                   "camera_frame": "opencv (x right, y down, z forward)"}, f, indent=2)
    topdown(sim, frames, gt, os.path.join(out, "topdown.png"), name)
    sim.close()
    print(f"[{name}] done in {time.time() - t0:.0f}s -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/sim.yaml")
    ap.add_argument("--out", default="sessions")
    ap.add_argument("--session", nargs="+", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    cfg = henv.load_config(a.config)
    if a.list:
        list_scene(cfg)
        return
    names = list(cfg["sessions"]) if a.all else a.session
    if not names:
        ap.error("give --session NAME ..., --all or --list")
    for n in names:
        if n not in cfg["sessions"]:
            ap.error(f"unknown session {n}; known: {list(cfg['sessions'])}")
        record(cfg, n, a.out, a.overwrite)


if __name__ == "__main__":
    main()
