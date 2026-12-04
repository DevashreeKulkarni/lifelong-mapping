"""Cold-start relocalisation of later sessions in the reference session (simulation).

  python scripts/localise.py --db S1 --query S1b S2 S3
  python scripts/localise.py --db S1 --query S2 --spread 10 --top-k 3        # quicker run
  python scripts/localise.py --db S1 --query S1b S2 S3 --brute-force          # also brute-force the cold-start frames
  python scripts/localise.py --query S1b S2 S3 --no-plain                      # only the depth-checked variant (faster)
  python scripts/localise.py --features aliked --matcher lightglue --tag aliked_lg --no-plain   # other local features

Pipeline per query frame:
  1. SALAD descriptor -> top-k most similar keyframes of the reference session.
  2. Local feature matches (default SuperPoint + LightGlue; see --features / --matcher) between the query and
     each candidate keyframe.
  3. Matched keyframe keypoints lifted to 3D world points with the keyframe's depth and ground-truth pose.
  4. PnP + RANSAC on (3D world point, 2D query pixel) for each candidate.
  5. Depth check: place the query's own depth in the world with each candidate pose and compare it with the
     keyframe's depth; keep the most consistent pose, reject it if consistency < --min-consistency.
     (The 'plain' variant skips this and keeps the most inliers, for comparison.)
  6. Compare with the query's ground-truth pose: success, wrong pose, or refused.

Queries per session: frame 0 (cold start, nothing seen before) + `--spread` evenly spaced frames.
Outputs in results/localisation/[<tag>/]: <query>.csv per session, summary.md, summary.json, failures/*.png
The keyframe database is cached in results/localisation/cache/ (SALAD descriptors once per reference session,
local features once per feature type).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.common.session import load_poses  # noqa: E402
from lifelong.localisation.geometry import (  # noqa: E402
    K_matrix, depth_consistency, lift_keypoints, pnp, pose_error)
from lifelong.change.uncertainty import proxy_from_localisation  # noqa: E402

OUT = os.path.join("results", "localisation")
CACHE = os.path.join("results", "localisation", "cache")


def load_frame(sess, i):
    rgb = np.asarray(Image.open(os.path.join(sess, "rgb", f"{i:06d}.png")).convert("RGB"))
    depth = np.asarray(Image.open(os.path.join(sess, "depth", f"{i:06d}.png")), dtype=np.float32) / 1000.0
    return rgb, depth


def build_db(sess, every, salad, matcher, K, features="superpoint", dmax=8.0, poses_file=None):
    """Keyframe database: SALAD descriptors (shared by all feature types) + local features and their 3D points.

    Poses come from poses.npy (simulation) or rtabmap_poses.npy (real); untracked frames are skipped.
    dmax: keypoints with depth beyond this are not lifted to 3D (real depth gets noisy far away).
    """
    name = os.path.basename(os.path.normpath(sess))
    cache = os.path.join(CACHE)
    os.makedirs(cache, exist_ok=True)
    dtag = "" if dmax == 8.0 else f"_d{dmax:g}"
    # 3D keypoints are lifted with the poses, and untracked frames are skipped, so both caches depend on the pose file
    ptag = "" if not poses_file else "_" + os.path.splitext(os.path.basename(poses_file))[0]
    salad_path = os.path.join(cache, f"salad_{name}_every{every}{ptag}.npy")
    feat_path = os.path.join(cache, f"feats_{name}_every{every}_{features}{dtag}{ptag}.pt")
    poses, valid_pose = load_poses(sess, poses_file)
    ids = [i for i in range(0, len(poses), every) if valid_pose[i]]
    db = {"session": name, "ids": ids, "poses": poses[ids], "features": features}

    have_salad = os.path.exists(salad_path)
    have_feats = os.path.exists(feat_path)
    if have_feats:
        print(f"[db] loading cached {features} features {feat_path}")
        db.update(torch.load(feat_path, weights_only=False))
    if have_salad:
        print(f"[db] loading cached SALAD descriptors {salad_path}")
        db["desc"] = np.load(salad_path)
    if have_salad and have_feats:
        return db

    t0 = time.time()
    desc, feats, xyzs, valids = [], [], [], []
    for n, i in enumerate(ids):
        rgb, depth = load_frame(sess, i)
        if not have_salad:
            desc.append(salad(rgb))
        if not have_feats:
            f = matcher.extract(rgb)
            xyz, valid = lift_keypoints(f["keypoints"].numpy(), depth, K, poses[i], dmax=dmax)
            feats.append(f)
            xyzs.append(xyz.astype(np.float32))
            valids.append(valid)
        if n % 20 == 0:
            print(f"[db] keyframe {n + 1}/{len(ids)}  ({time.time() - t0:.0f}s)")
    if not have_salad:
        db["desc"] = np.stack(desc)
        np.save(salad_path, db["desc"])
    if not have_feats:
        part = {"feats": feats, "xyz": xyzs, "valid": valids}
        torch.save(part, feat_path)
        db.update(part)
    print(f"[db] {len(ids)} keyframes in {time.time() - t0:.0f}s")
    return db


def localise(rgb, db, salad, matcher, Kmat, candidates=None, top_k=5, min_inliers=15,
             q_depth=None, kf_depth_fn=None, K=None, min_consistency=0.0):
    """Returns dict with pose estimate (or None), chosen keyframe, inliers, consistency, top-1 keyframe, timings.

    With q_depth/kf_depth_fn/K given (depth check on), every candidate pose is scored by depth consistency
    and the most consistent one wins; it is rejected if below min_consistency. Without them, most inliers wins.
    """
    t0 = time.time()
    d = salad(rgb)
    sims = db["desc"] @ d
    ranked = np.argsort(-sims)
    t_ret = time.time() - t0
    cands = ranked[:top_k] if candidates is None else candidates
    fq = matcher.extract(rgb)
    kq = fq["keypoints"].numpy()
    verify = q_depth is not None
    best = {"T": None, "inliers": 0, "kf": -1, "matches": None, "consistency": float("nan")}
    best_key = (-1.0, -1)
    for c in cands:
        m = matcher.match(db["feats"][c], fq)
        if len(m) == 0:
            continue
        ok = db["valid"][c][m[:, 0]]
        T, n_in = pnp(db["xyz"][c][m[ok, 0]], kq[m[ok, 1]], Kmat)
        if T is None or n_in < min_inliers:
            continue
        cons = depth_consistency(T, q_depth, kf_depth_fn(c), db["poses"][c], K) if verify else float("nan")
        key = (cons, n_in) if verify else (0.0, n_in)
        if key > best_key:
            best_key = key
            best = {"T": T, "inliers": n_in, "kf": int(c), "matches": m, "consistency": cons}
    if best["T"] is not None and verify and best["consistency"] < min_consistency:
        best["T"] = None  # pose found but rejected by the depth check
        best["rejected"] = True
    return {**best, "top1": int(ranked[0]), "kq": kq, "t_retrieval": t_ret, "t_total": time.time() - t0,
            "n_cands": len(cands)}


def draw_failure(path, q_rgb, kf_rgb, res, db, title):
    h = max(q_rgb.shape[0], kf_rgb.shape[0])
    canvas = np.zeros((h + 30, q_rgb.shape[1] + kf_rgb.shape[1], 3), np.uint8)
    canvas[30:30 + q_rgb.shape[0], :q_rgb.shape[1]] = q_rgb
    canvas[30:30 + kf_rgb.shape[0], q_rgb.shape[1]:] = kf_rgb
    if res["matches"] is not None and res["kf"] >= 0:
        kk = db["feats"][res["kf"]]["keypoints"].numpy()
        for a, b in res["matches"][:200]:
            p = tuple(int(x) for x in res["kq"][b] + [0, 30])
            q = tuple(int(x) for x in kk[a] + [q_rgb.shape[1], 30])
            cv2.line(canvas, p, q, (0, 255, 0), 1)
    cv2.putText(canvas, title, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    Image.fromarray(canvas).save(path)


def outcome(row):
    if row["success"]:
        return "success"
    return "wrong" if np.isfinite(row["t_err"]) else "refused"


def stats(rs):
    if not rs:
        return None
    te = np.array([r["t_err"] for r in rs])
    re = np.array([r["r_err"] for r in rs])
    oc = [r["outcome"] for r in rs]
    return {"n": len(rs),
            "success": 100 * oc.count("success") / len(rs),
            "wrong": 100 * oc.count("wrong") / len(rs),
            "refused": 100 * oc.count("refused") / len(rs),
            "med_t_cm": np.median(te) * 100, "med_r_deg": np.median(re),
            "med_time": np.median([r["time_s"] for r in rs]),
            "ret_success": 100 * np.mean([r["ret_success"] for r in rs])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--db", default="S1")
    ap.add_argument("--query", nargs="+", default=["S1b", "S2", "S3"])
    ap.add_argument("--db-every", type=int, default=3, help="keyframe every k-th reference frame")
    ap.add_argument("--spread", type=int, default=20, help="evenly spaced query frames per session (plus frame 0)")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--min-consistency", type=float, default=0.6,
                    help="depth check: reject a pose if less than this share of query depth agrees with the keyframe")
    ap.add_argument("--no-plain", action="store_true", help="skip the variant without the depth check")
    ap.add_argument("--brute-force", action="store_true", help="also match cold-start frames against every keyframe")
    ap.add_argument("--t-thr", type=float, default=0.10, help="success threshold, metres")
    ap.add_argument("--r-thr", type=float, default=5.0, help="success threshold, degrees")
    ap.add_argument("--n-failures", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--features", default="superpoint", help="superpoint | aliked | disk | sift | orb")
    ap.add_argument("--matcher", default="lightglue", help="lightglue | nn (nearest neighbour + ratio test)")
    ap.add_argument("--max-kpts", type=int, default=1024)
    ap.add_argument("--tag", default="", help="write results to results/localisation/<tag>/ instead")
    a = ap.parse_args()

    global OUT
    if a.tag:
        OUT = os.path.join("results", "localisation", a.tag)

    torch.set_num_threads(os.cpu_count() or 4)
    from lifelong.localisation.models import Matcher, Salad
    print(f"device: {a.device}")
    salad = Salad(a.device)
    matcher = Matcher(a.device, a.max_kpts, a.features, a.matcher)
    print(f"local features: {a.features} + {a.matcher}, max {a.max_kpts} keypoints")

    db_sess = os.path.join(a.root, a.db)
    K = json.load(open(os.path.join(db_sess, "intrinsics.json")))
    Kmat = K_matrix(K)
    db = build_db(db_sess, a.db_every, salad, matcher, K, a.features)
    os.makedirs(os.path.join(OUT, "failures"), exist_ok=True)
    kf_depth_fn = lambda c: load_frame(db_sess, db["ids"][c])[1]  # noqa: E731

    all_rows = {}
    failures = []
    for qname in a.query:
        qs = os.path.join(a.root, qname)
        gt = np.load(os.path.join(qs, "poses.npy"))
        frames = [0] + [int(i) for i in np.linspace(0, len(gt) - 1, a.spread + 1)[1:]]
        rows = []
        for i in frames:
            rgb, depth = load_frame(qs, i)
            variants = [] if a.no_plain else [("plain", None, False)]
            variants.append(("depth-check", None, True))
            if a.brute_force and i == 0:
                variants.append(("brute+depth", np.arange(len(db["ids"])), True))
            for vname, cands, verify in variants:
                res = localise(rgb, db, salad, matcher, Kmat, cands, a.top_k, a.min_inliers,
                               q_depth=depth if verify else None, kf_depth_fn=kf_depth_fn, K=K,
                               min_consistency=a.min_consistency)
                t_err, r_err = pose_error(res["T"], gt[i]) if res["T"] is not None else (np.inf, np.inf)
                rt, rr = pose_error(db["poses"][res["top1"]], gt[i])
                row = {"session": qname, "frame": i, "kind": "cold" if i == 0 else "spread", "method": vname,
                       "top1_kf": db["ids"][res["top1"]],
                       "best_kf": db["ids"][res["kf"]] if res["kf"] >= 0 else -1,
                       "inliers": res["inliers"], "consistency": res["consistency"],
                       "t_err": t_err, "r_err": r_err,
                       "success": bool(t_err <= a.t_thr and r_err <= a.r_thr),
                       "ret_t_err": rt, "ret_r_err": rr,
                       "ret_success": bool(rt <= a.t_thr and rr <= a.r_thr),
                       "time_s": res["t_total"], "n_cands": res["n_cands"]}
                uncertainty = proxy_from_localisation(res["inliers"], res["consistency"])
                row["translation_sigma_m"] = uncertainty["translation_sigma_m"]
                row["rotation_sigma_deg"] = uncertainty["rotation_sigma_deg"]
                row["outcome"] = outcome(row)
                rows.append(row)
                cons = f"{res['consistency']:.2f}" if np.isfinite(res["consistency"]) else "  - "
                print(f"[{qname} f{i:04d} {vname:<11}] inliers={res['inliers']:4d} cons={cons}  "
                      f"err={t_err * 100:7.2f} cm {r_err:6.2f} deg  {row['outcome'].upper():<7}  "
                      f"kf={row['best_kf']}  {res['t_total']:.1f}s")
                if row["outcome"] != "success" and vname == "depth-check":
                    failures.append((qs, i, rgb, res, row))
        all_rows[qname] = rows
        with open(os.path.join(OUT, f"{qname}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        # Keep uncertainty output separate and machine-readable.  Only the depth-verified variant is exported;
        # unqueried frames intentionally remain absent rather than pretending to have a covariance.
        uncertainty_frames = {
            str(r["frame"]): {"translation_sigma_m": r["translation_sigma_m"],
                              "rotation_sigma_deg": r["rotation_sigma_deg"],
                              "accepted": r["outcome"] != "refused",
                              "source": "inlier-depth-consistency proxy"}
            for r in rows if r["method"] == "depth-check"
        }
        with open(os.path.join(OUT, f"{qname}_pose_uncertainty.json"), "w") as f:
            json.dump({"frames": uncertainty_frames,
                       "warning": "Heuristic proxy, not a calibrated pose covariance."}, f, indent=2)

    # failures to inspect: wrong poses first (worst error), then refusals
    failures.sort(key=lambda x: (x[4]["outcome"] != "wrong", -min(x[4]["t_err"], 1e3)))
    for qs, i, rgb, res, row in failures[: a.n_failures]:
        kf = res["kf"] if res["kf"] >= 0 else res["top1"]
        kf_rgb, _ = load_frame(db_sess, db["ids"][kf])
        err = f"err {row['t_err'] * 100:.0f} cm / {row['r_err']:.0f} deg" if np.isfinite(row["t_err"]) else "no pose"
        title = (f"{row['session']} frame {i} ({row['outcome']}) vs {a.db} kf {db['ids'][kf]}: "
                 f"inliers {row['inliers']}, {err}")
        draw_failure(os.path.join(OUT, "failures", f"{row['session']}_f{i:04d}.png"), rgb, kf_rgb, res, db, title)

    methods = [m for m in ("plain", "depth-check", "brute+depth")]
    lines = [f"# Relocalisation in {a.db} (simulation, ground-truth poses)", "",
             f"Keyframes: every {a.db_every} frames of {a.db} ({len(db['ids'])}). Top-k = {a.top_k}, "
             f"min inliers = {a.min_inliers}, depth check: consistency >= {a.min_consistency}. "
             f"Success = within {a.t_thr * 100:.0f} cm and {a.r_thr:.0f} deg. Device: {a.device}. "
             f"Local features: {a.features} + {a.matcher} (max {a.max_kpts} keypoints).", "",
             "| Session | Queries | Method | Success % | Wrong pose % | Refused % | Median t err (cm) | "
             "Median R err (deg) | Retrieval-only success % | Median time (s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    every = [r for rows in all_rows.values() for r in rows]
    groups = [(q, rows) for q, rows in all_rows.items()] + ([("**All**", every)] if len(all_rows) > 1 else [])
    summary = {"features": a.features, "matcher": a.matcher, "max_kpts": a.max_kpts, "db": a.db,
               "min_consistency": a.min_consistency, "rows": []}
    for qname, rows in groups:
        for meth in methods:
            for label, kind in (("all", None), ("cold start", "cold")):
                rs = [r for r in rows if r["method"] == meth and (kind is None or r["kind"] == kind)]
                if meth == "brute+depth" and kind is None:
                    continue
                s = stats(rs)
                if s is None:
                    continue
                summary["rows"].append({"session": qname.strip("*"), "queries": label, "method": meth,
                                        **{k: float(v) for k, v in s.items()}})
                lines.append(f"| {qname} | {label} ({s['n']}) | {meth} | {s['success']:.0f} | {s['wrong']:.0f} | "
                             f"{s['refused']:.0f} | {s['med_t_cm']:.1f} | {s['med_r_deg']:.2f} | "
                             f"{s['ret_success']:.0f} | {s['med_time']:.1f} |")
    lines += ["",
              "Wrong pose = a pose was returned but it is outside the success threshold (the harmful case).",
              "Refused = no pose returned (too few inliers, or rejected by the depth check). Medians count refusals as infinite.",
              "plain = best of the top-k candidates by PnP inliers. depth-check = best by depth consistency, rejected below the threshold.",
              "Retrieval-only = take the top-1 keyframe's pose as the answer (no matching, no PnP).",
              "Simulation has no sensor noise and exact keyframe poses, so these numbers are an upper bound."]
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + "\n".join(lines))
    print(f"\nwrote {OUT}/summary.md, summary.json, per-session CSVs and failures/")


if __name__ == "__main__":
    main()
