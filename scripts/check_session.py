"""Sanity checks on a recorded session (no Habitat needed, so teammates can run it too).

  python scripts/check_session.py sessions/S1
  python scripts/check_session.py sessions/S2 --ref sessions/S1     # also check removed objects were seen in S1
  python scripts/check_session.py sessions/S1 --view                # open the fused cloud in Open3D

Checks:
  1. files and counts match, depth range, rotations are proper
  2. two overlapping frames back-projected into the world line up (tests the pose convention)
  3. every GT change box contains points in the session that should see it
Writes check_cloud.ply (a coarse fused cloud) into the session folder.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image


def load(sess):
    K = json.load(open(os.path.join(sess, "intrinsics.json")))
    poses = np.load(os.path.join(sess, "poses.npy"))
    gt = json.load(open(os.path.join(sess, "gt_changes.json")))
    return K, poses, gt


def backproject(sess, i, K, T, stride=4):
    d = np.asarray(Image.open(os.path.join(sess, "depth", f"{i:06d}.png")), dtype=np.float64) / 1000.0
    v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
    z = d[v, u]
    m = (z > 0.1) & (z < 8.0)
    u, v, z = u[m], v[m], z[m]
    pc = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], axis=1)
    return pc @ T[:3, :3].T + T[:3, 3]


def fused_cloud(sess, K, poses, every=5, stride=8):
    return np.concatenate([backproject(sess, i, K, poses[i], stride) for i in range(0, len(poses), every)])


def reprojection_error(sess, i, j, K, poses):
    """Project frame j's points into frame i and compare with frame i's depth. Median |dz| in metres."""
    pts = backproject(sess, j, K, poses[j], stride=8)
    T = poses[i]
    pc = (pts - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    m = z > 0.1
    u = np.round(pc[m, 0] / z[m] * K["fx"] + K["cx"]).astype(int)
    v = np.round(pc[m, 1] / z[m] * K["fy"] + K["cy"]).astype(int)
    di = np.asarray(Image.open(os.path.join(sess, "depth", f"{i:06d}.png")), dtype=np.float64) / 1000.0
    inb = (u >= 0) & (u < di.shape[1]) & (v >= 0) & (v < di.shape[0])
    zi = di[v[inb], u[inb]]
    zj = z[m][inb]
    ok = zi > 0.1
    if ok.sum() < 100:
        return None
    return float(np.median(np.abs(zi[ok] - zj[ok])))


def count_in_box(pts, g, margin=0.02, skip_bottom=0.03):
    """Points inside the GT box, ignoring the bottom few cm so the floor under an object doesn't count."""
    lo = np.array(g["bbox_min"]) - margin
    hi = np.array(g["bbox_max"]) + margin
    lo[1] = g["bbox_min"][1] + skip_bottom
    return int(np.all((pts >= lo) & (pts <= hi), axis=1).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--ref", help="reference session (e.g. sessions/S1) to check removed objects were visible")
    ap.add_argument("--view", action="store_true")
    a = ap.parse_args()
    s = a.session
    ok = True

    K, poses, gt = load(s)
    n_rgb = len(os.listdir(os.path.join(s, "rgb")))
    n_dep = len(os.listdir(os.path.join(s, "depth")))
    print(f"frames: rgb={n_rgb} depth={n_dep} poses={len(poses)}")
    ok &= n_rgb == n_dep == len(poses)
    meta_path = os.path.join(s, "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if meta.get("instance_ids"):
        instance_dir = os.path.join(s, "instance")
        n_instance = len(os.listdir(instance_dir)) if os.path.isdir(instance_dir) else 0
        has_map = os.path.exists(os.path.join(s, "instance_map.json"))
        print(f"instances: frames={n_instance} map={'yes' if has_map else 'MISSING'}")
        ok &= n_instance == len(poses) and has_map

    d0 = np.asarray(Image.open(os.path.join(s, "depth", "000000.png")))
    print(f"depth dtype={d0.dtype}, frame0 range {d0[d0 > 0].min()}..{d0.max()} mm")
    ok &= d0.dtype == np.uint16

    R = poses[:, :3, :3]
    orth = np.abs(R @ R.transpose(0, 2, 1) - np.eye(3)).max()
    dets = np.linalg.det(R)
    print(f"rotations: max |RR^T - I| = {orth:.2e}, det in [{dets.min():.4f}, {dets.max():.4f}]")
    ok &= orth < 1e-4 and np.allclose(dets, 1, atol=1e-4)

    # Camera y axis (down in OpenCV) should point roughly along world -y (Habitat y is up)
    down = (R[:, :, 1] @ np.array([0, -1, 0])).mean()
    print(f"camera 'down' vs world down: mean cosine = {down:.3f} (expect ~0.97 for 15 deg pitch)")
    ok &= down > 0.8

    # Overlap test: frame i+2's points reprojected into frame i must land on the same depth
    errs = [e for i in np.linspace(0, len(poses) - 3, 20).astype(int)
            if (e := reprojection_error(s, i, i + 2, K, poses)) is not None]
    med = float(np.median(errs))
    print(f"overlap alignment: median depth error reprojecting frame i+2 into i = {med * 100:.2f} cm (expect < 1 cm)")
    ok &= med < 0.01

    pts = fused_cloud(s, K, poses)
    print(f"fused cloud: {len(pts)} points")
    for g in gt:
        box = ({**g, "bbox_min": g["new_bbox_min"], "bbox_max": g["new_bbox_max"]}
               if g["type"] == "moved" else g)
        n = count_in_box(pts, box)
        expect = "> 0" if g["type"] in ("added", "moved") else "~0"
        print(f"  {g['type']:<8} {g['object']:<40} points in box here: {n:6d} (expect {expect})")
        if g["type"] in ("added", "moved"):
            ok &= n > 50
    if a.ref:
        Kr, Pr, _ = load(a.ref)
        ref_pts = fused_cloud(a.ref, Kr, Pr)
        for g in gt:
            if g["type"] in ("removed", "moved"):
                box = ({**g, "bbox_min": g["old_bbox_min"], "bbox_max": g["old_bbox_max"]}
                       if g["type"] == "moved" else g)
                n = count_in_box(ref_pts, box)
                print(f"  {g['type']:<8} {g['object']:<40} points in old box in ref: {n:6d} (expect > 0)")
                ok &= n > 50

    try:
        import open3d as o3d
        pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
        pc = pc.voxel_down_sample(0.02)
        out = os.path.join(s, "check_cloud.ply")
        o3d.io.write_point_cloud(out, pc)
        print(f"wrote {out}")
        if a.view:
            o3d.visualization.draw_geometries([pc])
    except ImportError:
        pass

    print("\nALL CHECKS PASSED" if ok else "\nSOME CHECKS FAILED, paste this output")


if __name__ == "__main__":
    main()
