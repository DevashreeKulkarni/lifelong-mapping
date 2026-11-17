"""Run non-destructive real-session mapping improvements and measurements.

Outputs are written below results/real_mapping_experiments/. Existing RTAB-Map
poses and TSDF meshes are never replaced.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.localisation.geometry import K_matrix, lift_keypoints, pnp, pose_error  # noqa: E402
from lifelong.mapping.real_refinement import (  # noqa: E402
    RefinementConfig, frame_cloud, load_depth, load_intrinsics, load_rgb,
    mesh_depth_metrics, pose_delta, quality_frames, refine_pose_graph,
    trajectory_metrics)
from lifelong.mapping.tsdf import TSDFConfig, extract_surface_mesh, integrate_session  # noqa: E402


def save_topdown(mesh: o3d.geometry.TriangleMesh, path: str, title: str,
                 use_vertex_color: bool = False):
    v = np.asarray(mesh.vertices)
    colors = np.asarray(mesh.vertex_colors)
    floor = float(np.percentile(v[:, 1], 5))
    keep = (v[:, 1] > floor - 0.10) & (v[:, 1] < floor + 1.8)
    fig, ax = plt.subplots(figsize=(7, 7))
    point_color = np.clip(colors[keep], 0.0, 1.0) if use_vertex_color and len(colors) == len(v) else "black"
    ax.scatter(v[keep, 0], v[keep, 2], c=point_color, s=0.15, linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def build_candidate(session: str, poses: np.ndarray, frames: np.ndarray,
                    out_dir: str, name: str) -> tuple[str, dict]:
    os.makedirs(out_dir, exist_ok=True)
    poses_path = os.path.abspath(os.path.join(out_dir, f"poses_{name}.npy"))
    np.save(poses_path, poses)
    cfg = TSDFConfig(voxel_size=0.025, depth_max=3.0, weight_threshold=5.0,
                     block_count=10000, min_cluster_triangles=500,
                     clean_depth_edges=True, taubin_iterations=8,
                     every_k_frames=1)
    t0 = time.time()
    grid = integrate_session(session, cfg, poses_file=poses_path,
                             frame_indices=frames, show_progress=True)
    mesh = extract_surface_mesh(grid, cfg, is_real=True)
    mesh_path = os.path.join(out_dir, f"{name}.ply")
    o3d.io.write_triangle_mesh(mesh_path, mesh)
    save_topdown(mesh, os.path.join(out_dir, f"{name}_topdown_bw.png"), name.replace("_", " ").title())
    save_topdown(mesh, os.path.join(out_dir, f"{name}_topdown_color.png"),
                 name.replace("_", " ").title(), use_vertex_color=True)
    return mesh_path, {
        "runtime_s": time.time() - t0,
        "integrated_frames": int(len(frames)),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.triangles)),
    }


def classical_features(method: str, rgb: np.ndarray):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if method == "orb":
        detector = cv2.ORB_create(nfeatures=1500, fastThreshold=10)
    elif method == "sift":
        detector = cv2.SIFT_create(nfeatures=1500, contrastThreshold=0.02)
    else:
        raise ValueError(method)
    kp, desc = detector.detectAndCompute(gray, None)
    points = np.array([k.pt for k in kp], dtype=np.float32) if kp else np.empty((0, 2), np.float32)
    return points, desc


def classical_matches(method: str, d0, d1) -> np.ndarray:
    if d0 is None or d1 is None or len(d0) < 2 or len(d1) < 2:
        return np.empty((0, 2), int)
    norm = cv2.NORM_HAMMING if method == "orb" else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm).knnMatch(d0, d1, k=2)
    return np.array([(m.queryIdx, m.trainIdx) for m, n in pairs if m.distance < 0.8 * n.distance], dtype=int)


def feature_pairs(poses: np.ndarray, max_pairs: int = 12):
    adjacent = [(int(i), int(min(i + 3, len(poses) - 1)), "local")
                for i in np.linspace(0, len(poses) - 4, max_pairs).astype(int)]
    xyz, R = poses[:, :3, 3], poses[:, :3, :3]
    loops = []
    for i in np.linspace(0, len(poses) - 1, max_pairs * 3).astype(int):
        distance = np.linalg.norm(xyz - xyz[i], axis=1)
        for j in np.argsort(distance):
            if abs(int(j) - int(i)) < 60 or distance[j] > 0.50:
                continue
            angle = np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[j]) - 1) / 2, -1, 1)))
            if angle < 50:
                pair = (min(int(i), int(j)), max(int(i), int(j)), "revisit")
                if pair not in loops:
                    loops.append(pair)
                break
        if len(loops) >= max_pairs // 2:
            break
    return adjacent + loops


def score_feature_method(session: str, poses: np.ndarray, method: str,
                         learned=None) -> list[dict]:
    K = load_intrinsics(session)
    Kmat = K_matrix(K)
    cfg = RefinementConfig(cloud_voxel=0.05)
    rows = []
    cache = {}
    for i, j, kind in feature_pairs(poses):
        t0 = time.time()
        if learned is None:
            if i not in cache:
                cache[i] = classical_features(method, load_rgb(session, i))
            if j not in cache:
                cache[j] = classical_features(method, load_rgb(session, j))
            k0, d0 = cache[i]
            k1, d1 = cache[j]
            matches = classical_matches(method, d0, d1)
        else:
            matcher = learned
            if i not in cache:
                cache[i] = matcher.extract(load_rgb(session, i))
            if j not in cache:
                cache[j] = matcher.extract(load_rgb(session, j))
            f0, f1 = cache[i], cache[j]
            k0, k1 = f0["keypoints"].numpy(), f1["keypoints"].numpy()
            matches = matcher.match(f0, f1)
        depth = load_depth(session, i)
        xyz, valid = lift_keypoints(k0, depth, K, poses[i], dmax=3.0)
        if len(matches):
            good = valid[matches[:, 0]]
            T, inliers = pnp(xyz[matches[good, 0]], k1[matches[good, 1]], Kmat)
        else:
            T, inliers = None, 0
        t_err, r_err = pose_error(T, poses[j]) if T is not None else (np.inf, np.inf)
        # Dense RGB-D alignment is an independent local geometry reference.
        c0, c1 = frame_cloud(session, i, K, cfg), frame_cloud(session, j, K, cfg)
        initial = np.linalg.inv(poses[j]) @ poses[i]
        reg = o3d.pipelines.registration.registration_icp(
            c0, c1, cfg.icp_distance, initial,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30))
        T_icp = poses[i] @ np.linalg.inv(reg.transformation)
        icp_t, icp_r = pose_delta(T_icp, T) if T is not None else (np.inf, np.inf)
        rows.append({
            "session": os.path.basename(session), "method": method, "pair_type": kind,
            "frame0": i, "frame1": j, "keypoints0": int(len(k0)), "keypoints1": int(len(k1)),
            "matches": int(len(matches)), "valid_depth_matches": int(good.sum()) if len(matches) else 0,
            "pnp_inliers": int(inliers),
            "pnp_inlier_ratio": float(inliers / max(1, int(good.sum()))) if len(matches) else 0.0,
            "pose_error_vs_rtab_t_cm": float(t_err * 100), "pose_error_vs_rtab_r_deg": float(r_err),
            "pose_error_vs_icp_t_cm": float(icp_t * 100), "pose_error_vs_icp_r_deg": float(icp_r),
            "icp_fitness": float(reg.fitness), "runtime_s": float(time.time() - t0),
        })
        print(f"  {method:<22} {kind:<7} {i:04d}->{j:04d}: {len(matches):4d} matches, "
              f"{inliers:3d} PnP inliers, {rows[-1]['runtime_s']:.2f}s", flush=True)
    return rows


def summarize_features(rows: list[dict]) -> dict:
    out = {}
    for method in sorted({r["method"] for r in rows}):
        rs = [r for r in rows if r["method"] == method]
        finite = [r for r in rs if np.isfinite(r["pose_error_vs_icp_t_cm"])]
        out[method] = {
            "pairs": len(rs),
            "median_keypoints": float(np.median([r["keypoints0"] for r in rs])),
            "median_matches": float(np.median([r["matches"] for r in rs])),
            "median_pnp_inliers": float(np.median([r["pnp_inliers"] for r in rs])),
            "pnp_success_rate": float(np.mean([r["pnp_inliers"] >= 15 for r in rs])),
            "median_pose_error_vs_icp_cm": float(np.median([r["pose_error_vs_icp_t_cm"] for r in finite])) if finite else None,
            "median_runtime_s": float(np.median([r["runtime_s"] for r in rs])),
        }
    return out


def plot_trajectories(session_name: str, variants: dict[str, np.ndarray], path: str,
                      use_color: bool = False):
    fig, ax = plt.subplots(figsize=(7, 6))
    styles = ["-", "--", ":"]
    colors = ["#0072B2", "#D55E00", "#009E73"] if use_color else ["black"] * 3
    for (name, poses), style, color in zip(variants.items(), styles, colors):
        ax.plot(poses[:, 0, 3], poses[:, 2, 3], style, color=color, lw=1.4, label=name)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.set_title(f"{session_name}: trajectory variants")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--sessions", nargs="+", default=["RS1", "RS2"])
    ap.add_argument("--out", default="results/real_mapping_experiments")
    ap.add_argument("--skip-features", action="store_true")
    ap.add_argument("--skip-tsdf", action="store_true")
    ap.add_argument("--learned", action="store_true", help="include SuperPoint+LightGlue")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {"config": vars(args), "sessions": {}, "features": {}}
    feature_rows = []
    learned_matcher = None
    if args.learned and not args.skip_features:
        from lifelong.localisation.models import Matcher
        learned_matcher = Matcher("cpu", max_kpts=1024)

    for name in args.sessions:
        session = os.path.join(args.root, name)
        out_dir = os.path.join(args.out, name)
        os.makedirs(out_dir, exist_ok=True)
        original = np.load(os.path.join(session, "rtabmap_poses.npy"))
        print(f"\n=== {name}: baseline diagnostics ===", flush=True)
        baseline = trajectory_metrics(session, original)
        print(f"=== {name}: RGB-D pose graph refinement ===", flush=True)
        refined, refine_info = refine_pose_graph(session, original, RefinementConfig())
        np.save(os.path.join(out_dir, "poses_rgbd_refined.npy"), refined)
        refined_metrics = trajectory_metrics(session, refined)
        print(f"=== {name}: RGB-D + ArUco pose graph refinement ===", flush=True)
        aruco_refined, aruco_refine_info = refine_pose_graph(
            session, original, RefinementConfig(), use_aruco=True)
        np.save(os.path.join(out_dir, "poses_rgbd_aruco_refined.npy"), aruco_refined)
        aruco_refined_metrics = trajectory_metrics(session, aruco_refined)
        frames_original, quality_original = quality_frames(session, original)
        frames_refined, quality_refined = quality_frames(session, refined)
        frames_aruco_refined, quality_aruco_refined = quality_frames(session, aruco_refined)
        plot_trajectories(name, {"existing RTAB-Map": original, "RGB-D refined": refined,
                                 "RGB-D + ArUco": aruco_refined},
                          os.path.join(out_dir, "trajectory_comparison_bw.png"))
        plot_trajectories(name, {"existing RTAB-Map": original, "RGB-D refined": refined,
                                 "RGB-D + ArUco": aruco_refined},
                          os.path.join(out_dir, "trajectory_comparison_color.png"), use_color=True)
        session_result = {
            "baseline_trajectory": baseline,
            "refinement": refine_info,
            "refined_trajectory": refined_metrics,
            "quality_original": quality_original,
            "quality_refined": quality_refined,
            "aruco_refinement": aruco_refine_info,
            "aruco_refined_trajectory": aruco_refined_metrics,
            "quality_aruco_refined": quality_aruco_refined,
            "maps": {},
        }
        existing_mesh = os.path.join(session, "tsdf_mesh.ply")
        session_result["maps"]["existing"] = mesh_depth_metrics(session, original, existing_mesh)
        existing = o3d.io.read_triangle_mesh(existing_mesh)
        save_topdown(existing, os.path.join(out_dir, "existing_topdown_bw.png"),
                     "Existing TSDF")
        save_topdown(existing, os.path.join(out_dir, "existing_topdown_color.png"),
                     "Existing TSDF", use_vertex_color=True)
        if not args.skip_tsdf:
            print(f"=== {name}: quality-filtered TSDF with existing poses ===", flush=True)
            mesh_a, build_a = build_candidate(session, original, frames_original, out_dir, "filtered_existing_poses")
            session_result["maps"]["filtered_existing_poses"] = {
                **build_a, **mesh_depth_metrics(session, original, mesh_a)}
            print(f"=== {name}: quality-filtered TSDF with refined poses ===", flush=True)
            mesh_b, build_b = build_candidate(session, refined, frames_refined, out_dir, "filtered_refined_poses")
            session_result["maps"]["filtered_refined_poses"] = {
                **build_b, **mesh_depth_metrics(session, refined, mesh_b)}
            print(f"=== {name}: quality-filtered TSDF with RGB-D + ArUco poses ===", flush=True)
            mesh_c, build_c = build_candidate(
                session, aruco_refined, frames_aruco_refined, out_dir,
                "filtered_aruco_refined_poses")
            session_result["maps"]["filtered_aruco_refined_poses"] = {
                **build_c, **mesh_depth_metrics(session, aruco_refined, mesh_c)}
        if not args.skip_features:
            print(f"=== {name}: feature and matcher ablation ===", flush=True)
            feature_rows += score_feature_method(session, original, "orb")
            feature_rows += score_feature_method(session, original, "sift")
            if learned_matcher is not None:
                feature_rows += score_feature_method(session, original, "superpoint_lightglue", learned_matcher)
        summary["sessions"][name] = session_result
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(session_result, f, indent=2)

    if feature_rows:
        with open(os.path.join(args.out, "feature_pairs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(feature_rows[0]))
            w.writeheader()
            w.writerows(feature_rows)
        summary["features"] = summarize_features(feature_rows)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {args.out}/summary.json", flush=True)


if __name__ == "__main__":
    main()
