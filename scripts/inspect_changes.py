"""Show the camera images behind each detected change, to check it by eye (useful without ground truth).

  python scripts/inspect_changes.py --ref RS1 --query RS2 --query-poses poses_in_RS1.npy
  python scripts/inspect_changes.py --ref S1 --query S2            # works for simulation too

For every cluster in results/change/changes_<query>.json, picks one reference frame and one query frame whose
camera looks at the cluster's centre (in front of the camera, near the image centre, 0.5-3.5 m away) and saves
them side by side with the centre marked: removed = should be there on the left, gone on the right;
added = absent on the left, present on the right. Output: results/change/inspect_<query>/cluster_XX.png and a
contact sheet results/change/inspect_<query>.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.common.session import load_poses  # noqa: E402


def best_view(session, poses, valid, K, X, depth_rng=(0.5, 3.5)):
    """Frame whose camera sees point X closest to the image centre and at a comfortable distance."""
    best, score = None, np.inf
    for i in np.nonzero(valid)[0]:
        T = poses[i]
        pc = (X - T[:3, 3]) @ T[:3, :3]
        z = pc[2]
        if not depth_rng[0] < z < depth_rng[1]:
            continue
        u = pc[0] / z * K["fx"] + K["cx"]
        v = pc[1] / z * K["fy"] + K["cy"]
        du, dv = (u - K["cx"]) / K["width"], (v - K["cy"]) / K["height"]
        if abs(du) > 0.4 or abs(dv) > 0.4:
            continue
        s = du * du + dv * dv + 0.02 * (z - 1.8) ** 2
        if s < score:
            best, score = (int(i), float(u), float(v), float(z)), s
    return best


def panel(session, view, label, color):
    if view is None:
        img = np.zeros((480, 640, 3), np.uint8)
        cv2.putText(img, f"{label}: no frame sees this spot", (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)
        return img
    i, u, v, z = view
    img = np.array(Image.open(os.path.join(session, "rgb", f"{i:06d}.png")).convert("RGB"))
    r = int(max(15, 0.35 * img.shape[1] * 0.5 / max(z, 0.5)))
    cv2.circle(img, (int(u), int(v)), r, color, 3)
    cv2.circle(img, (int(u), int(v)), 4, color, -1)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, f"{label}  frame {i}  ({z:.1f} m away)", (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="RS1")
    ap.add_argument("--query", default="RS2")
    ap.add_argument("--ref-poses", default=None)
    ap.add_argument("--query-poses", default=None, help="query poses in the reference frame, e.g. poses_in_RS1.npy")
    ap.add_argument("--changes", default=None, help="default results/change/changes_<query>.json")
    a = ap.parse_args()

    ref, qry = os.path.join(a.root, a.ref), os.path.join(a.root, a.query)
    Pr, vr = load_poses(ref, a.ref_poses)
    Pq, vq = load_poses(qry, a.query_poses)
    Kr = json.load(open(os.path.join(ref, "intrinsics.json")))
    Kq = json.load(open(os.path.join(qry, "intrinsics.json")))
    data = json.load(open(a.changes or os.path.join("results", "change", f"changes_{a.query}.json")))
    clusters = sorted(data["clusters"], key=lambda c: -c["num_points"])
    out_dir = os.path.join("results", "change", f"inspect_{a.query}")
    os.makedirs(out_dir, exist_ok=True)

    rows = []
    for k, c in enumerate(clusters):
        X = np.array(c["centroid"])
        col = (255, 60, 48) if c["type"] == "removed" else (48, 209, 88)
        left = panel(ref, best_view(ref, Pr, vr, Kr, X), f"{a.ref} (before)", col)
        right = panel(qry, best_view(qry, Pq, vq, Kq, X), f"{a.query} (after)", col)
        h = max(left.shape[0], right.shape[0])
        pad = lambda im: np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)))  # noqa: E731
        pair = np.hstack([pad(left), np.full((h, 8, 3), 255, np.uint8), pad(right)])
        title = np.zeros((34, pair.shape[1], 3), np.uint8)
        cv2.putText(title, f"#{k:02d} {c['type'].upper()}  {c['num_points']} pts, {c['largest_side']:.2f} m, "
                    f"centre ({X[0]:.2f}, {X[1]:.2f}, {X[2]:.2f})  match: {c.get('match') or 'none'}",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
        img = np.vstack([title, pair])
        Image.fromarray(img).save(os.path.join(out_dir, f"cluster_{k:02d}.png"))
        rows.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
        print(f"#{k:02d} {c['type']:<8} {c['num_points']:5d} pts  centre {np.round(X, 2).tolist()}  -> "
              f"{out_dir}/cluster_{k:02d}.png")
    if rows:
        w = max(r.shape[1] for r in rows)
        sheet = np.vstack([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows])
        Image.fromarray(sheet).save(os.path.join("results", "change", f"inspect_{a.query}.png"))
        print(f"contact sheet: results/change/inspect_{a.query}.png")


if __name__ == "__main__":
    main()
