"""Per-detection evidence features, to see what separates real changes from artefacts (glass, floor patches).

  python scripts/diagnose_changes.py --ref RS1 --query RS2 --query-poses poses_in_RS1.npy --config configs/change_real.yaml

Uses the same settings as detect_changes.py but without growing, so the cluster order and numbers match
`--set grow=false`. For every cluster prints:
  height     centroid height above the floor (m)          thick   vertical extent (m)
  pts        changed points                               views   distinct camera positions (0.5 m bins) that saw through it
  gap_med    median of (seen depth - point depth) over see-through observations (m)
  gap_iqr    spread (interquartile range) of that gap: small = always the same surface behind (real removal),
             large = depth jumps around (glass, reflections)
  self_free  share of the point's OWN session's observations that saw through it (flicker within one walk)
  invalid    share of observing pixels whose 5x5 neighbourhood has missing depth
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.change.detect import (  # noqa: E402
    _depth, changed_mask, cluster, confirmed_surface, floor_height, visibility_votes)
from lifelong.common.session import load_poses  # noqa: E402


def evidence(pts, session, cfg, poses_file):
    """Per-observation see-through gaps, viewpoints and invalid-depth flags for a small set of points."""
    K = json.load(open(os.path.join(session, "intrinsics.json")))
    P, valid = load_poses(session, poses_file)
    gaps = [[] for _ in range(len(pts))]
    views = [set() for _ in range(len(pts))]
    inval = np.zeros(len(pts))
    seen = np.zeros(len(pts))
    k3, k5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)
    for i in range(0, len(P), cfg["vis_every"]):
        if not valid[i]:
            continue
        d = _depth(session, i)
        d_near = cv2.erode(d, k3)
        bad = cv2.dilate((d <= 0.1).astype(np.uint8), k5) > 0
        T = P[i]
        pc = (pts - T[:3, 3]) @ T[:3, :3]
        z = pc[:, 2]
        ok = (z > 0.1) & (z < cfg["depth_max"])
        idx = np.nonzero(ok)[0]
        u = np.round(pc[idx, 0] / z[idx] * K["fx"] + K["cx"]).astype(int)
        v = np.round(pc[idx, 1] / z[idx] * K["fy"] + K["cy"]).astype(int)
        inb = (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
        idx, u, v = idx[inb], u[inb], v[inb]
        seen[idx] += 1
        inval[idx] += bad[v, u]
        dn = d_near[v, u]
        free = (dn > 0.1) & (dn > z[idx] + cfg["free_margin"])
        cam = tuple(np.floor(T[:3, 3][[0, 2]] / 0.5).astype(int))
        for j, g in zip(idx[free], (dn - z[idx])[free]):
            gaps[j].append(g)
            views[j].add(cam)
    return gaps, views, inval / np.maximum(seen, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="RS1")
    ap.add_argument("--query", default="RS2")
    ap.add_argument("--ref-poses")
    ap.add_argument("--query-poses")
    ap.add_argument("--config", default="configs/change_real.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cache = os.path.join("results", "change", "cache")
    ref, qry = os.path.join(a.root, a.ref), os.path.join(a.root, a.query)

    p_ref, _, _ = confirmed_surface(ref, cfg, cache, a.ref_poses)
    p_qry, _, _ = confirmed_surface(qry, cfg, cache, a.query_poses)
    fy = floor_height(p_ref)
    rows = []
    for kind, pts, own, own_p, other, other_p in (("removed", p_ref, ref, a.ref_poses, qry, a.query_poses),
                                                   ("added", p_qry, qry, a.query_poses, ref, a.ref_poses)):
        f, o = visibility_votes(pts, other, cfg, other_p)
        m = changed_mask(f, o, cfg)
        sub = pts[m]
        for idx in cluster(sub, cfg):
            cp = sub[idx]
            gaps, views, inval = evidence(cp, other, cfg, other_p)
            sf, so = visibility_votes(cp, own, cfg, own_p)
            allg = np.concatenate([np.array(g) for g in gaps if g]) if any(gaps) else np.zeros(1)
            q1, q2, q3 = np.percentile(allg, [25, 50, 75])
            rows.append({"type": kind, "pts": len(idx), "centroid": cp.mean(0),
                         "height": cp[:, 1].mean() - fy, "thick": np.ptp(cp[:, 1]),
                         "views": float(np.median([len(v) for v in views])), "gap_med": q2, "gap_iqr": q3 - q1,
                         "self_free": float((sf / np.maximum(sf + so, 1)).mean()), "invalid": float(inval.mean())})
    rows.sort(key=lambda r: -r["pts"])
    print(f"floor y = {fy:.2f}\n")
    print(f"{'#':>2} {'type':<8} {'pts':>5} {'centre (x, y, z)':<22} {'height':>6} {'thick':>6} {'views':>5} "
          f"{'gap_med':>7} {'gap_iqr':>7} {'self_free':>9} {'invalid':>7}")
    for k, r in enumerate(rows):
        c = r["centroid"]
        print(f"{k:>2} {r['type']:<8} {r['pts']:>5} ({c[0]:5.2f},{c[1]:5.2f},{c[2]:5.2f})    {r['height']:6.2f} "
              f"{r['thick']:6.2f} {r['views']:5.0f} {r['gap_med']:7.2f} {r['gap_iqr']:7.2f} {r['self_free']:9.2f} "
              f"{r['invalid']:7.2f}")


if __name__ == "__main__":
    main()
