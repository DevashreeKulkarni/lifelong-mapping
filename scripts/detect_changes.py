"""Detect added and removed objects between a reference session and later sessions, and score them.

  python scripts/detect_changes.py --ref S1 --query S1b S2 S3
  python scripts/detect_changes.py --ref S1 --query S2 --set min_ratio=0.7 --set min_cluster_points=100   # tuning

Outputs (results/change/):
  changes_<query>.json     detected clusters (type, centroid, bbox, points, matched GT object)
  metrics.md               precision / recall / F1, recall by size, false alarms on the no-change control
  results/figures/change_<query>.png   top-down overlay: reference map, added (green), removed (red), GT boxes
Surfaces are cached in results/change/cache/ (delete it after changing voxel_size, depth_max or tsdf_every).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.change.detect import (  # noqa: E402
    changed_mask, cluster, confirmed_surface, describe, floor_height, grow_objects, metrics, size_class,
    visibility_votes)
from lifelong.change.instances import associate_moved, label_points  # noqa: E402
from lifelong.common.session import load_poses  # noqa: E402

OUT = os.path.join("results", "change")


def parse_set(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def detect(ref, qry, cfg, cache, ref_poses=None, qry_poses=None,
           query_transform=None, query_uncertainty=None, moved_candidates=None):
    t0 = time.time()
    p_ref, c_ref, n_ref_raw = confirmed_surface(ref, cfg, cache, ref_poses)
    p_qry, _, n_qry_raw = confirmed_surface(
        qry, cfg, cache, qry_poses, query_transform, query_uncertainty)
    t1 = time.time()
    # Reference points seen through by the aligned query are removed; query points seen through by
    # the reference are added.  Estimated query uncertainty expands the corresponding thresholds.
    f_r, o_r = visibility_votes(
        p_ref, qry, cfg, qry_poses, query_transform, query_uncertainty)
    ref_pose_array, _ = load_poses(ref, ref_poses)
    ref_uncertainty = np.zeros((len(ref_pose_array), 2), dtype=np.float64)
    f_q, o_q = visibility_votes(
        p_qry, ref, cfg, ref_poses, pose_uncertainty=ref_uncertainty)
    removed = changed_mask(f_r, o_r, cfg)
    added = changed_mask(f_q, o_q, cfg)
    t2 = time.time()
    clusters, rejected = [], []
    floor_y = floor_height(p_ref)  # both sessions are in the reference frame
    prior = cfg.get("size_prior", False)
    for kind, pts, m, source, transform in (
            ("removed", p_ref, removed, ref, None),
            ("added", p_qry, added, qry, query_transform)):
        sub = pts[m]
        full = np.nonzero(m)[0]
        seeds = [full[idx] for idx in cluster(sub, cfg)]  # changed-point clusters, as indices into pts
        if prior:
            # Object size prior: movable objects sit between min/max centre height above the floor and have a
            # vertical size between min/max_vertical_extent. Rejects floor patches (flat, at floor level),
            # door-sized panels and high glass (artefacts of real depth sensing).
            kept = []
            for s_ in seeds:
                h = float(pts[s_, 1].mean() - floor_y)
                v = float(np.ptp(pts[s_, 1]))
                if (cfg["min_centre_height"] <= h <= cfg["max_centre_height"]
                        and cfg["min_vertical_extent"] <= v <= cfg["max_vertical_extent"]):
                    kept.append(s_)
                else:
                    r = describe(pts, s_, kind)
                    r["centre_height"], r["vertical_extent"] = round(h, 3), round(v, 3)
                    rejected.append(r)
            seeds = kept
        if cfg.get("grow", False) and seeds:
            # removed objects are grown in the reference surface, added objects in the query surface
            for region, parts, grew in grow_objects(pts, seeds, floor_y, cfg):
                c = describe(pts, region, kind)
                c["fragments"] = len(parts)
                c["changed_points"] = int(sum(len(p) for p in parts))
                c["grown"] = bool(grew)
                c.update(label_points(pts[region], source, cfg.get("instance_label_every", 2),
                                      cfg.get("instance_depth_tolerance", 0.05), transform))
                clusters.append(c)
        else:
            for s in seeds:
                c = describe(pts, s, kind)
                c["fragments"], c["changed_points"], c["grown"] = 1, int(len(s)), False
                c.update(label_points(pts[s], source, cfg.get("instance_label_every", 2),
                                      cfg.get("instance_depth_tolerance", 0.05), transform))
                clusters.append(c)
    if cfg.get("associate_moved", True):
        clusters = associate_moved(
            clusters, moved_candidates=moved_candidates,
            min_displacement_m=float(cfg.get("moved_min_displacement_m", 0.35)))
    info = {"ref_points": len(p_ref), "query_points": len(p_qry), "ref_points_raw": n_ref_raw,
            "query_points_raw": n_qry_raw, "removed_points": int(removed.sum()),
            "added_points": int(added.sum()), "t_surface": t1 - t0, "t_visibility": t2 - t1,
            "t_total": time.time() - t0, "floor_y": floor_y, "rejected_by_size_prior": rejected}
    return clusters, (p_ref, c_ref), (p_ref[removed], p_qry[added]), info


def overlay(path, ref_map, changed, clusters, gts, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    P, C = ref_map
    floor = float(np.percentile(P[:, 1], 5))
    m = (P[:, 1] > floor + 0.05) & (P[:, 1] < floor + 1.5)
    fig, ax = plt.subplots(figsize=(8, 9))
    ax.set_facecolor("#1b1b1b")
    o = np.argsort(P[m, 1])
    ax.scatter(P[m][o, 0], P[m][o, 2], c=C[m][o] / 255.0, s=0.6, marker="s", linewidths=0, alpha=0.45)
    rem, add = changed
    for pts, col in ((rem, "#ff3b30"), (add, "#30d158")):
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 2], c=col, s=1.2, marker="s", linewidths=0)
    for g in gts:
        boxes = ([(g["old_bbox_min"], g["old_bbox_max"], "#ff3b30"),
                  (g["new_bbox_min"], g["new_bbox_max"], "#30d158")]
                 if g["type"] == "moved" else
                 [(g["bbox_min"], g["bbox_max"], "#30d158" if g["type"] == "added" else "#ff3b30")])
        for lo, hi, col in boxes:
            ax.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2],
                                   fill=False, ec=col, lw=1.5, ls="--"))
            ax.text(lo[0], lo[2] - 0.06, g["object"].replace("frl_apartment_", "").split("_:")[0],
                    color=col, fontsize=7)
    for c in clusters:
        ec = "white" if c.get("match") else "#ffd60a"
        boxes = ([(c["old_bbox_min"], c["old_bbox_max"]), (c["new_bbox_min"], c["new_bbox_max"])]
                 if c["type"] == "moved" else [(c["bbox_min"], c["bbox_max"])])
        for lo, hi in boxes:
            ax.add_patch(Rectangle((lo[0], lo[2]), hi[0] - lo[0], hi[2] - lo[2], fill=False, ec=ec, lw=1.2))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.set_title(title, fontsize=10)
    fig.text(0.5, 0.01, "red = removed points, green = added points, dashed = ground truth, "
             "white box = correct detection, yellow box = false detection", ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="S1")
    ap.add_argument("--query", nargs="+", default=["S1b", "S2", "S3"])
    ap.add_argument("--config", default="configs/change.yaml")
    ap.add_argument("--set", action="append", help="override a config value, e.g. --set min_ratio=0.7")
    ap.add_argument("--ref-poses", help="pose file of the reference session (default poses.npy, else rtabmap_poses.npy)")
    ap.add_argument("--query-poses", help="pose file of the query sessions in the reference frame, e.g. poses_in_RS1.npy")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    cfg.update(parse_set(a.set))
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join("results", "figures"), exist_ok=True)
    cache = os.path.join(OUT, "cache")
    ref = os.path.join(a.root, a.ref)

    rows = []
    for q in a.query:
        qs = os.path.join(a.root, q)
        gt_path = os.path.join(qs, "gt_changes.json")
        gts = json.load(open(gt_path)) if os.path.exists(gt_path) else []
        clusters, ref_map, changed, info = detect(ref, qs, cfg, cache, a.ref_poses, a.query_poses)
        m = metrics(clusters, gts, cfg["match_margin"])
        with open(os.path.join(OUT, f"changes_{q}.json"), "w") as f:
            json.dump({"ref": a.ref, "query": q, "config": cfg, "info": info, "metrics": m,
                       "clusters": clusters}, f, indent=2)
        title = (f"{a.ref} vs {q}: {m['clusters']} detections, {m['true_pos_clusters']} correct"
                 + (f", {m['gt_found']}/{m['gt']} changes found" if gts else " (control: nothing changed)"))
        overlay(os.path.join("results", "figures", f"change_{q}.png"), ref_map, changed, clusters, gts, title)
        rows.append((q, m, info))

        print(f"\n=== {a.ref} vs {q} ===  confirmed surfaces {info['ref_points']:,} of {info['ref_points_raw']:,} / "
              f"{info['query_points']:,} of {info['query_points_raw']:,} pts, "
              f"changed points: removed {info['removed_points']:,}, added {info['added_points']:,}  "
              f"({info['t_total']:.0f}s)")
        for c in sorted(clusters, key=lambda c: -c["num_points"]):
            grow = (f"  [grown from {c['fragments']} fragment(s), {c['changed_points']} changed pts]"
                    if c.get("grown") and c["type"] != "moved" else "")
            location = (f"{np.round(c['old_centroid'], 2).tolist()} -> "
                        f"{np.round(c['new_centroid'], 2).tolist()}"
                        if c["type"] == "moved" else str(np.round(c["centroid"], 2).tolist()))
            label = c.get("instance_object") or "unlabelled"
            print(f"  {c['type']:<8} {c['num_points']:6d} pts  size {c['largest_side']:.2f} m  "
                  f"location {location}  object={label} -> {c['match'] or 'FALSE POSITIVE'}{grow}")
        for r in info["rejected_by_size_prior"]:
            print(f"  (rejected by size prior: {r['type']} {r['num_points']} pts, centre "
                  f"{r['centre_height']:.2f} m above floor, {r['vertical_extent']:.2f} m tall)")
        for g in gts:
            print(f"  GT {g['type']:<8} {g['object']:<40} [{size_class(g)}]  "
                  f"{'found' if g['object'] not in m['missed'] else 'MISSED'}")
        if gts:
            print(f"  precision {m['precision']:.2f}  recall {m['recall']:.2f}  F1 {m['f1']:.2f}")
        else:
            print(f"  false alarms: {m['clusters']}")

    lines = [f"# Change detection vs {a.ref}", "",
             "| Pair | Detections | Correct | False | GT changes | Found | Precision | Recall | F1 | "
             "Recall small | Recall medium | Recall large |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for q, m, _ in rows:
        bs = m["recall_by_size"]
        cell = lambda s: f"{bs[s][0]}/{bs[s][1]}" if s in bs else "-"  # noqa: E731
        if m["gt"]:
            lines.append(f"| {a.ref} vs {q} | {m['clusters']} | {m['true_pos_clusters']} | {m['false_pos_clusters']} | "
                         f"{m['gt']} | {m['gt_found']} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | "
                         f"{cell('small')} | {cell('medium')} | {cell('large')} |")
        else:
            lines.append(f"| {a.ref} vs {q} (control) | {m['clusters']} | - | {m['clusters']} (false alarms) | 0 | - | "
                         f"- | - | - | - | - | - |")
    lines += ["", "A detection is correct if its type matches and its centroid lies inside a ground-truth box grown by "
              f"{cfg['match_margin'] * 100:.0f} cm. Size = largest side of the GT box: small < 0.7 m, medium 0.7-1.2 m, "
              "large > 1.2 m. Simulation has no sensor noise, so these numbers are an upper bound.", "",
              "Settings: " + ", ".join(f"{k}={v}" for k, v in cfg.items())]
    with open(os.path.join(OUT, "metrics.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:4 + len(rows)]))
    print(f"\nwrote {OUT}/metrics.md, {OUT}/changes_*.json, results/figures/change_*.png")


if __name__ == "__main__":
    main()
