"""Relocalise a real session in another one and align them (no ground truth).

  python scripts/relocalise_real.py --ref RS1 --query RS2
  python scripts/relocalise_real.py --ref RS1 --query RS2 --spread 60 --tol 0.08

Steps:
  1. Keyframe database of the reference session from its RTAB-Map poses (every 3rd tracked frame).
  2. Relocalise frame 0 + `--spread` evenly spaced frames of the query session: SALAD top-k, local features,
     EPnP-RANSAC + LM, depth check (tolerance --tol, threshold --min-consistency).
  3. Each accepted frame implies a transform from the query session's frame to the reference frame. Their
     consensus is the alignment; frames that disagree with it by more than 10 cm / 5 deg are counted as likely
     wrong poses (a ground-truth-free proxy for success / wrong).
  4. ICP refinement of the query TSDF surface onto the reference surface, starting from the consensus.
  5. Writes <query>/poses_in_<ref>.npy (query poses in the reference frame) for change detection, and
     results/real/align_<query>_to_<ref>.{json,md,png}.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from lifelong.common.session import load_poses  # noqa: E402
from lifelong.localisation.align import (  # noqa: E402
    consensus, gravity_tilt_deg, icp_refine, implied_transform, rot_angle_deg, transform_gap)
from lifelong.localisation.geometry import K_matrix, depth_consistency, pnp  # noqa: E402
import localise as L  # noqa: E402  (reuses build_db and load_frame)

OUT = os.path.join("results", "real")


def relocalise(rgb, depth, db, salad, matcher, Kmat, K, kf_depth, top_k, min_inliers, tol, min_cons):
    t0 = time.time()
    ranked = np.argsort(-(db["desc"] @ salad(rgb)))
    fq = matcher.extract(rgb)
    kq = fq["keypoints"].numpy()
    best = None
    for c in ranked[:top_k]:
        m = matcher.match(db["feats"][c], fq)
        if len(m) == 0:
            continue
        ok = db["valid"][c][m[:, 0]]
        T, n_in = pnp(db["xyz"][c][m[ok, 0]], kq[m[ok, 1]], Kmat)
        if T is None or n_in < min_inliers:
            continue
        cons = depth_consistency(T, depth, kf_depth(c), db["poses"][c], K, tol=tol)
        if best is None or (cons, n_in) > (best["cons"], best["inliers"]):
            best = {"T": T, "cons": cons, "inliers": n_in, "kf": int(db["ids"][c])}
    res = best or {"T": None, "cons": float("nan"), "inliers": 0, "kf": -1}
    res["accepted"] = best is not None and best["cons"] >= min_cons
    res["time"] = time.time() - t0
    return res


def topdown_png(path, ref_pts, qry_before, qry_after, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, q, sub in ((axes[0], qry_before, "before ICP (relocalisation consensus)"), (axes[1], qry_after, "after ICP")):
        for p, col, lab in ((ref_pts, "#9aa0a6", "reference"), (q, "#ff9f0a", "query (aligned)")):
            k = np.random.default_rng(0).choice(len(p), min(len(p), 60000), replace=False)
            ax.scatter(p[k, 0], p[k, 2], s=0.3, c=col, label=lab, linewidths=0)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_title(sub)
        ax.legend(markerscale=20, loc="upper right")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("z (m)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="RS1")
    ap.add_argument("--query", default="RS2")
    ap.add_argument("--spread", type=int, default=40, help="evenly spaced query frames (plus frame 0)")
    ap.add_argument("--db-every", type=int, default=3)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--min-inliers", type=int, default=15)
    ap.add_argument("--tol", type=float, default=0.08, help="depth-check tolerance (m); 5 cm in simulation")
    ap.add_argument("--min-consistency", type=float, default=0.8)
    ap.add_argument("--dmax", type=float, default=4.0, help="max keypoint depth used for 3D points (m)")
    ap.add_argument("--features", default="superpoint")
    ap.add_argument("--matcher", default="lightglue")
    ap.add_argument("--no-icp", action="store_true")
    ap.add_argument("--ref-poses", help="reference pose file, e.g. poses_rgbd_refined.npy (default rtabmap_poses.npy)")
    ap.add_argument("--query-poses", help="query session's own pose file (default rtabmap_poses.npy)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    os.makedirs(OUT, exist_ok=True)

    from lifelong.localisation.models import Matcher, Salad
    ref, qry = os.path.join(a.root, a.ref), os.path.join(a.root, a.query)
    K = json.load(open(os.path.join(ref, "intrinsics.json")))
    Kq = json.load(open(os.path.join(qry, "intrinsics.json")))
    Kmat = K_matrix(Kq)  # PnP uses the query camera's intrinsics
    salad, matcher = Salad(a.device), Matcher(a.device, 1024, a.features, a.matcher)
    db = L.build_db(ref, a.db_every, salad, matcher, K, a.features, dmax=a.dmax, poses_file=a.ref_poses)
    kf_depth = lambda c: L.load_frame(ref, db["ids"][c])[1]  # noqa: E731

    P_own, valid = load_poses(qry, a.query_poses)  # query session's own poses (its own frame)
    cand = np.nonzero(valid)[0]
    frames = sorted(set([int(cand[0])] + [int(cand[i]) for i in np.linspace(0, len(cand) - 1, a.spread + 1)[1:].astype(int)]))
    rows, Ts, idx_acc = [], [], []
    for i in frames:
        rgb, depth = L.load_frame(qry, i)
        r = relocalise(rgb, depth, db, salad, matcher, Kmat, Kq, kf_depth, a.top_k, a.min_inliers, a.tol,
                       a.min_consistency)
        row = {"frame": i, "accepted": bool(r["accepted"]), "inliers": r["inliers"], "consistency": r["cons"],
               "kf": r["kf"], "time_s": r["time"]}
        if r["accepted"]:
            Ts.append(implied_transform(r["T"], P_own[i]))
            idx_acc.append(len(rows))
            row["T_ref_q"] = r["T"].tolist()
        rows.append(row)
        cs = f"{r['cons']:.2f}" if np.isfinite(r["cons"]) else " -  "
        print(f"[{a.query} f{i:04d}] inliers={r['inliers']:4d} cons={cs}  "
              f"{'ACCEPTED' if r['accepted'] else 'refused '}  kf={r['kf']}  {r['time']:.1f}s", flush=True)

    traj = P_own[valid, :3, 3]
    T_cons, inl, gaps = consensus(Ts, traj)
    n_q, n_acc = len(rows), len(Ts)
    if T_cons is None or not inl.any():
        sys.exit(f"Only {n_acc} accepted frames and no consensus; cannot align {a.query} to {a.ref}.")
    for k, ri in enumerate(idx_acc):
        rows[ri]["gap_m"], rows[ri]["gap_deg"] = float(gaps[k, 0]), float(gaps[k, 1])
        rows[ri]["agrees"] = bool(inl[k])
    # Disagreement of each frame at its own camera position (pose-error proxy)
    own_err = []
    for k, ri in enumerate(idx_acc):
        p = P_own[rows[ri]["frame"]][:3, 3][None]
        own_err.append(transform_gap(T_cons, Ts[k], p)[0])
    own_err = np.array(own_err)

    T_final, icp = T_cons, None
    from lifelong.change.detect import surface_points
    scfg = {"surface": "tsdf", "voxel_size": 0.02, "depth_max": 3.5, "weight_threshold": 3.0, "tsdf_every": 2}
    cache = os.path.join("results", "change", "cache")
    p_ref, _ = surface_points(ref, scfg, cache, a.ref_poses)
    p_qry, _ = surface_points(qry, scfg, cache, a.query_poses)
    if not a.no_icp:
        T_icp, fit, rmse = icp_refine(p_qry, p_ref, T_cons)
        dmove, drot = transform_gap(T_icp, T_cons, traj)
        icp = {"fitness": fit, "inlier_rmse_m": rmse, "correction_m": dmove, "correction_deg": drot}
        T_final = T_icp

    aligned = np.full_like(P_own, np.nan)
    aligned[valid] = T_final @ P_own[valid]
    out_name = f"poses_in_{a.ref}{'_' + os.path.splitext(os.path.basename(a.query_poses))[0] if a.query_poses else ''}.npy"
    np.save(os.path.join(qry, out_name), aligned)

    tilt_c, tilt_f = gravity_tilt_deg(T_cons), gravity_tilt_deg(T_final)
    summary = {
        "ref": a.ref, "query": a.query, "features": f"{a.features}+{a.matcher}", "depth_tol_m": a.tol,
        "min_consistency": a.min_consistency, "queries": n_q, "accepted": n_acc,
        "agreeing": int(inl.sum()), "disagreeing": int((~inl).sum()),
        "median_disagreement_at_camera_m": float(np.median(own_err[inl])) if inl.any() else None,
        "gravity_tilt_consensus_deg": tilt_c, "gravity_tilt_final_deg": tilt_f, "icp": icp,
        "yaw_deg": float(np.degrees(np.arctan2(T_final[0, 2], T_final[2, 2]))),
        "T_ref_from_query": T_final.tolist(), "T_consensus": T_cons.tolist(),
        "median_time_s": float(np.median([r["time_s"] for r in rows])), "rows": rows,
    }
    tag = f"{a.query}_to_{a.ref}" + ("_" + os.path.splitext(os.path.basename(a.ref_poses))[0] if a.ref_poses else "")
    with open(os.path.join(OUT, f"align_{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    lines = [f"# Real relocalisation and alignment: {a.query} in {a.ref} (no ground truth)", "",
             f"Features {a.features}+{a.matcher}; SALAD top-{a.top_k}; EPnP-RANSAC + LM; depth check tolerance "
             f"{a.tol * 100:.0f} cm, accept >= {a.min_consistency}; keypoints up to {a.dmax:g} m.", "",
             "| Measure | Value |", "|---|---|",
             f"| Query frames | {n_q} (frame 0 + {a.spread} spread) |",
             f"| Accepted by depth check | {n_acc} ({100 * n_acc / n_q:.0f}%) |",
             f"| Agree with consensus (within 15 cm / 5°) | {int(inl.sum())} ({100 * inl.sum() / max(n_q, 1):.0f}% of queries) |",
             f"| Accepted but disagree (likely wrong poses) | {int((~inl).sum())} ({100 * (~inl).sum() / max(n_q, 1):.0f}% of queries) |",
             f"| Median disagreement at the camera, agreeing frames | {100 * summary['median_disagreement_at_camera_m']:.1f} cm |",
             f"| Gravity tilt of the alignment (should be ~0) | {tilt_c:.2f}° consensus, {tilt_f:.2f}° after ICP |",
             f"| Yaw between the sessions' frames | {summary['yaw_deg']:.1f}° |"]
    if icp:
        lines += [f"| ICP fitness (share of query surface within 5 cm of reference) | {icp['fitness']:.2f} |",
                  f"| ICP residual (RMSE) | {100 * icp['inlier_rmse_m']:.1f} cm |",
                  f"| ICP correction to the consensus | {100 * icp['correction_m']:.1f} cm, {icp['correction_deg']:.2f}° |"]
    lines += [f"| Median time per query (CPU) | {summary['median_time_s']:.1f} s |", "",
              "No ground truth: agreement between frames is a proxy. It shows relocalisation is self-consistent; it "
              "assumes both RTAB-Map trajectories are accurate. ArUco markers will give absolute error."]
    with open(os.path.join(OUT, f"align_{tag}.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    q_before = p_qry @ T_cons[:3, :3].T + T_cons[:3, 3]
    q_after = p_qry @ T_final[:3, :3].T + T_final[:3, 3]
    topdown_png(os.path.join(OUT, f"align_{tag}.png"), p_ref, q_before, q_after,
                f"{a.query} aligned to {a.ref}: grey = {a.ref} surface, orange = {a.query} surface")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {qry}/{out_name} and {OUT}/align_{tag}.{{json,md,png}}")


if __name__ == "__main__":
    main()
