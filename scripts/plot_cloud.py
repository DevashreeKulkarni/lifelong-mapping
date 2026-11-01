"""Presentation figure: top-down views of fused clouds in real colours, with GT change boxes.

  python scripts/plot_cloud.py S1 S2                 # -> results/figures/cloud_S1_S2.png
  python scripts/plot_cloud.py S1 S2 S3 --max-height 1.6

The floor is removed so the furniture is visible, and points are drawn lowest first so tops of objects sit on top.
GT boxes come from the second and later sessions (green added, red removed).
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402


def fuse_rgb(sess, every=3, stride=3, voxel=0.02):
    K = json.load(open(os.path.join(sess, "intrinsics.json")))
    poses = np.load(os.path.join(sess, "poses.npy"))
    P, C = [], []
    for i in range(0, len(poses), every):
        d = np.asarray(Image.open(os.path.join(sess, "depth", f"{i:06d}.png")), dtype=np.float64) / 1000.0
        rgb = np.asarray(Image.open(os.path.join(sess, "rgb", f"{i:06d}.png")))[..., :3]
        v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
        z = d[v, u]
        m = (z > 0.1) & (z < 6.0)
        u, v, z = u[m], v[m], z[m]
        pc = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], axis=1)
        T = poses[i]
        P.append(pc @ T[:3, :3].T + T[:3, 3])
        C.append(rgb[v, u])
    P = np.concatenate(P)
    C = np.concatenate(C)
    # voxel downsample: keep one point per voxel
    _, keep = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)
    return P[keep], C[keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="session names, e.g. S1 S2")
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--floor-cut", type=float, default=0.04, help="drop points this close to the floor (m)")
    ap.add_argument("--max-height", type=float, default=1.3, help="drop points above this height (m)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    clouds = {}
    for s in a.sessions:
        print(f"fusing {s} ...")
        clouds[s] = fuse_rgb(os.path.join(a.root, s))

    allp = np.concatenate([p for p, _ in clouds.values()])
    floor = float(np.percentile(allp[:, 1], 5))  # most low points are floor
    xlim = np.percentile(allp[:, 0], [0.5, 99.5]) + [-0.3, 0.3]
    zlim = np.percentile(allp[:, 2], [0.5, 99.5]) + [-0.3, 0.3]

    n = len(a.sessions)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 8), squeeze=False)
    for ax, s in zip(axes[0], a.sessions):
        P, C = clouds[s]
        m = (P[:, 1] > floor + a.floor_cut) & (P[:, 1] < floor + a.max_height)
        P, C = P[m], C[m]
        order = np.argsort(P[:, 1])  # draw low first, high on top
        ax.set_facecolor("#1b1b1b")
        ax.scatter(P[order, 0], P[order, 2], c=C[order] / 255.0, s=1.2, marker="s", linewidths=0)
        gt_path = os.path.join(a.root, s, "gt_changes.json")
        gt = json.load(open(gt_path)) if os.path.exists(gt_path) else []
        for g in gt:
            col = "#2ecc71" if g["type"] == "added" else "#e74c3c"
            lo, hi = g["bbox_min"], g["bbox_max"]
            ax.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fill=False, ec=col, lw=2))
            name = g["object"].replace("frl_apartment_", "").split("_:")[0]
            ax.text(lo[0], lo[2] - 0.08, f"{'+' if g['type'] == 'added' else '-'} {name}", color=col,
                    fontsize=8, fontweight="bold")
        ax.set_xlim(*xlim)
        ax.set_ylim(zlim[1], zlim[0])
        ax.set_aspect("equal")
        ax.set_title(f"{s}" + (f": {len(gt)} changes vs S1" if gt else ""), fontsize=12)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
    fig.suptitle("Fused RGB-D clouds, top-down (floor removed). Green = added, red = removed", fontsize=11)
    fig.tight_layout()
    out = a.out or os.path.join("results", "figures", f"cloud_{'_'.join(a.sessions)}.png")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
