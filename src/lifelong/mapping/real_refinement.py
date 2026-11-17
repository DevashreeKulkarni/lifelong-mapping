"""Offline diagnostics and RGB-D pose refinement for the RealSense sessions.

The routines here intentionally preserve the original RTAB-Map output.  They
write alternative trajectories and maps so improvements can be measured rather
than judged only from a screenshot.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import cv2
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class RefinementConfig:
    keyframe_stride: int = 3
    depth_min: float = 0.30
    depth_max: float = 3.00
    cloud_voxel: float = 0.05
    icp_distance: float = 0.10
    icp_iterations: int = 35
    loop_radius: float = 0.45
    loop_min_frame_gap: int = 30
    loop_max_angle_deg: float = 40.0
    loop_min_fitness: float = 0.35
    loop_max_rmse: float = 0.055
    aruco_dictionary: str = "DICT_5X5_100"
    aruco_min_shared: int = 1
    aruco_max_center_residual: float = 0.04
    aruco_min_icp_fitness: float = 0.15


def load_intrinsics(session: str) -> dict:
    with open(os.path.join(session, "intrinsics.json")) as f:
        return json.load(f)


def load_depth(session: str, frame: int) -> np.ndarray:
    return np.asarray(Image.open(os.path.join(session, "depth", f"{frame:06d}.png")), dtype=np.float32) / 1000.0


def load_rgb(session: str, frame: int) -> np.ndarray:
    return np.asarray(Image.open(os.path.join(session, "rgb", f"{frame:06d}.png")).convert("RGB"))


def _intrinsic(K: dict) -> o3d.camera.PinholeCameraIntrinsic:
    return o3d.camera.PinholeCameraIntrinsic(
        int(K["width"]), int(K["height"]), K["fx"], K["fy"], K["cx"], K["cy"])


def frame_cloud(session: str, frame: int, K: dict, cfg: RefinementConfig) -> o3d.geometry.PointCloud:
    rgb = o3d.geometry.Image(load_rgb(session, frame))
    depth_mm = np.asarray(Image.open(os.path.join(session, "depth", f"{frame:06d}.png")), dtype=np.uint16).copy()
    depth_mm[(depth_mm < int(cfg.depth_min * 1000)) | (depth_mm > int(cfg.depth_max * 1000))] = 0
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        rgb, o3d.geometry.Image(depth_mm), depth_scale=1000.0,
        depth_trunc=cfg.depth_max, convert_rgb_to_intensity=False)
    cloud = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, _intrinsic(K))
    cloud = cloud.voxel_down_sample(cfg.cloud_voxel)
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=3.0 * cfg.cloud_voxel, max_nn=30))
    return cloud


def rotation_error_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def pose_delta(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    d = np.linalg.inv(T_a) @ T_b
    return float(np.linalg.norm(d[:3, 3])), rotation_error_deg(d[:3, :3])


def reprojection_error(session: str, i: int, j: int, K: dict, poses: np.ndarray,
                       stride: int = 8, depth_max: float = 3.0) -> float | None:
    """Median z-depth disagreement after projecting frame j into frame i."""
    d_j = load_depth(session, j)
    v, u = np.mgrid[0:d_j.shape[0]:stride, 0:d_j.shape[1]:stride]
    z = d_j[v, u]
    good = (z > 0.1) & (z < depth_max)
    u, v, z = u[good], v[good], z[good]
    pc = np.stack([(u - K["cx"]) * z / K["fx"],
                   (v - K["cy"]) * z / K["fy"], z], axis=1)
    world = pc @ poses[j, :3, :3].T + poses[j, :3, 3]
    pi = (world - poses[i, :3, 3]) @ poses[i, :3, :3]
    zp = pi[:, 2]
    front = zp > 0.1
    uu = np.round(pi[front, 0] / zp[front] * K["fx"] + K["cx"]).astype(int)
    vv = np.round(pi[front, 1] / zp[front] * K["fy"] + K["cy"]).astype(int)
    zp = zp[front]
    d_i = load_depth(session, i)
    inside = (uu >= 0) & (uu < d_i.shape[1]) & (vv >= 0) & (vv < d_i.shape[0])
    measured = d_i[vv[inside], uu[inside]]
    predicted = zp[inside]
    valid = (measured > 0.1) & (measured < depth_max)
    if int(valid.sum()) < 100:
        return None
    return float(np.median(np.abs(measured[valid] - predicted[valid])))


def trajectory_metrics(session: str, poses: np.ndarray, sample_count: int = 60) -> dict:
    K = load_intrinsics(session)
    xyz = poses[:, :3, 3]
    step = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    rel_R = np.einsum("nij,njk->nik", np.transpose(poses[:-1, :3, :3], (0, 2, 1)), poses[1:, :3, :3])
    angles = Rotation.from_matrix(rel_R).magnitude() * 180.0 / np.pi
    result = {
        "frames": int(len(poses)),
        "tracked": int(np.all(np.isfinite(poses), axis=(1, 2)).sum()),
        "path_length_m": float(step.sum()),
        "loop_gap_xz_m": float(np.linalg.norm(xyz[-1, [0, 2]] - xyz[0, [0, 2]])),
        "height_range_m": float(np.ptp(xyz[:, 1])),
        "step_median_cm": float(np.median(step) * 100),
        "step_p95_cm": float(np.percentile(step, 95) * 100),
        "step_max_cm": float(step.max() * 100),
        "jumps_over_10cm": int((step > 0.10).sum()),
        "rotation_p95_deg": float(np.percentile(angles, 95)),
        "rotation_max_deg": float(angles.max()),
    }
    for gap in (1, 2, 5, 10):
        errors = []
        for i in np.linspace(0, len(poses) - gap - 1, sample_count).astype(int):
            err = reprojection_error(session, int(i), int(i + gap), K, poses)
            if err is not None:
                errors.append(err * 100.0)
        result[f"reproj_gap{gap}_median_cm"] = float(np.median(errors)) if errors else math.nan
        result[f"reproj_gap{gap}_p90_cm"] = float(np.percentile(errors, 90)) if errors else math.nan
        result[f"reproj_gap{gap}_max_cm"] = float(np.max(errors)) if errors else math.nan
    return result


def _icp(source: o3d.geometry.PointCloud, target: o3d.geometry.PointCloud,
         initial: np.ndarray, cfg: RefinementConfig):
    reg = o3d.pipelines.registration.registration_icp(
        source, target, cfg.icp_distance, initial,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=cfg.icp_iterations))
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source, target, cfg.icp_distance, reg.transformation)
    return reg, info


def aruco_centers_3d(session: str, frame: int, K: dict, cfg: RefinementConfig) -> dict[int, np.ndarray]:
    """Detect static ArUco tags and lift their centres with the recorded depth.

    The marker side length is not required: depth supplies metric scale.  A
    small centre patch is used instead of marker corners because RealSense
    depth is unreliable at the black/white sticker boundary.
    """
    rgb = load_rgb(session, frame)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dictionary_id = getattr(cv2.aruco, cfg.aruco_dictionary)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(dictionary_id),
        cv2.aruco.DetectorParameters())
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        return {}
    depth = load_depth(session, frame)
    out = {}
    for quad, marker_id in zip(corners, np.asarray(ids).reshape(-1)):
        quad = quad[0]
        u, v = quad.mean(axis=0)
        side = float(np.mean(np.linalg.norm(quad - np.roll(quad, 1, axis=0), axis=1)))
        radius = max(2, int(round(0.12 * side)))
        ui, vi = int(round(u)), int(round(v))
        patch = depth[max(0, vi - radius):vi + radius + 1,
                      max(0, ui - radius):ui + radius + 1]
        valid = patch[(patch >= cfg.depth_min) & (patch <= cfg.depth_max)]
        if len(valid) < 4:
            continue
        z = float(np.median(valid))
        out[int(marker_id)] = np.array([
            (u - K["cx"]) * z / K["fx"],
            (v - K["cy"]) * z / K["fy"], z], dtype=np.float64)
    return out


def _rigid_transform(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares SE(3) transform mapping corresponding source points to target."""
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    U, _, Vt = np.linalg.svd((source - source_mean).T @ (target - target_mean))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = target_mean - R @ source_mean
    predicted = source @ R.T + T[:3, 3]
    return T, float(np.sqrt(np.mean(np.sum((predicted - target) ** 2, axis=1))))


def _aruco_edges(session: str, ids: np.ndarray, clouds: list[o3d.geometry.PointCloud],
                 K: dict, poses: np.ndarray, cfg: RefinementConfig):
    """Propose non-local marker loops and verify each proposal with dense ICP."""
    observations = [aruco_centers_3d(session, int(frame), K, cfg) for frame in ids]
    proposed = []
    for a, obs_a in enumerate(observations):
        candidates = []
        for b in range(a + 1, len(ids)):
            if ids[b] - ids[a] < cfg.loop_min_frame_gap:
                continue
            shared = sorted(set(obs_a) & set(observations[b]))
            if len(shared) < cfg.aruco_min_shared:
                continue
            candidates.append((len(shared), int(ids[b] - ids[a]), b, shared))
        if candidates:
            # One strongest long-range proposal per marker keyframe avoids
            # over-weighting a slowly moving video sequence.
            _, _, b, shared = max(candidates)
            proposed.append((a, b, shared))

    accepted = []
    used = set()
    for a, b, shared in proposed:
        # Suppress nearly duplicate video-frame edges.
        bucket = (int(ids[a] // 9), int(ids[b] // 9))
        if bucket in used:
            continue
        used.add(bucket)
        source = np.stack([observations[a][marker] for marker in shared])
        target = np.stack([observations[b][marker] for marker in shared])
        prior = np.linalg.inv(poses[ids[b]]) @ poses[ids[a]]
        if len(shared) >= 3:
            initial, marker_rmse = _rigid_transform(source, target)
        else:
            # One or two coplanar marker centres cannot determine a full 3-D
            # rotation.  Preserve the SLAM relative rotation and use the tags
            # only to correct translation; dense ICP below estimates the rest.
            initial = prior.copy()
            initial[:3, 3] = np.mean(target - source @ initial[:3, :3].T, axis=0)
            predicted = source @ initial[:3, :3].T + initial[:3, 3]
            marker_rmse = float(np.sqrt(np.mean(np.sum((predicted - target) ** 2, axis=1))))
        if marker_rmse > cfg.aruco_max_center_residual:
            continue
        prior_delta_t, prior_delta_r = pose_delta(prior, initial)
        if prior_delta_t > 0.75 or prior_delta_r > 45.0:
            continue
        reg, info = _icp(clouds[a], clouds[b], initial, cfg)
        if reg.fitness < cfg.aruco_min_icp_fitness or reg.inlier_rmse > cfg.loop_max_rmse:
            continue
        accepted.append((a, b, reg, info, marker_rmse, len(shared)))
    detected_frames = sum(bool(obs) for obs in observations)
    detected_markers = sum(len(obs) for obs in observations)
    return accepted, {
        "aruco_detected_keyframes": int(detected_frames),
        "aruco_marker_observations": int(detected_markers),
        "aruco_loop_candidates": int(len(proposed)),
        "aruco_loops_accepted": int(len(accepted)),
    }


def _correction_interpolation(original: np.ndarray, ids: np.ndarray,
                              optimized: np.ndarray) -> np.ndarray:
    correction = optimized @ np.linalg.inv(original[ids])
    keys = ids.astype(float)
    if ids[-1] != len(original) - 1:
        keys = np.r_[keys, len(original) - 1]
        correction = np.concatenate([correction, correction[-1:]])
    frame_ids = np.arange(len(original), dtype=float)
    trans = np.stack([np.interp(frame_ids, keys, correction[:, d, 3]) for d in range(3)], axis=1)
    rot = Slerp(keys, Rotation.from_matrix(correction[:, :3, :3]))(frame_ids).as_matrix()
    smooth = np.tile(np.eye(4), (len(original), 1, 1))
    smooth[:, :3, :3] = rot
    smooth[:, :3, 3] = trans
    return smooth @ original


def refine_pose_graph(session: str, poses: np.ndarray, cfg: RefinementConfig,
                      verbose: bool = True, use_aruco: bool = False) -> tuple[np.ndarray, dict]:
    """Refine a sparse RGB-D pose graph and smoothly transfer corrections to all frames."""
    t0 = time.time()
    K = load_intrinsics(session)
    ids = np.arange(0, len(poses), cfg.keyframe_stride, dtype=int)
    if ids[-1] != len(poses) - 1:
        ids = np.r_[ids, len(poses) - 1]
    clouds = []
    for n, frame in enumerate(ids):
        if verbose and n % 25 == 0:
            print(f"  cloud {n + 1}/{len(ids)} (frame {frame})", flush=True)
        clouds.append(frame_cloud(session, int(frame), K, cfg))

    graph = o3d.pipelines.registration.PoseGraph()
    for frame in ids:
        graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(poses[frame]))

    consecutive_fitness, consecutive_rmse = [], []
    for a in range(len(ids) - 1):
        initial = np.linalg.inv(poses[ids[a + 1]]) @ poses[ids[a]]
        reg, info = _icp(clouds[a], clouds[a + 1], initial, cfg)
        graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
            a, a + 1, reg.transformation, info, uncertain=False))
        consecutive_fitness.append(reg.fitness)
        consecutive_rmse.append(reg.inlier_rmse)

    xyz = poses[ids, :3, 3]
    rotations = poses[ids, :3, :3]
    candidates, accepted = 0, 0
    for a in range(len(ids)):
        distance = np.linalg.norm(xyz - xyz[a], axis=1)
        for b in np.argsort(distance):
            if ids[b] - ids[a] < cfg.loop_min_frame_gap or distance[b] > cfg.loop_radius:
                continue
            angle = rotation_error_deg(rotations[a].T @ rotations[b])
            if angle > cfg.loop_max_angle_deg:
                continue
            candidates += 1
            initial = np.linalg.inv(poses[ids[b]]) @ poses[ids[a]]
            reg, info = _icp(clouds[a], clouds[b], initial, cfg)
            if reg.fitness >= cfg.loop_min_fitness and reg.inlier_rmse <= cfg.loop_max_rmse:
                graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                    a, int(b), reg.transformation, info, uncertain=True))
                accepted += 1
            break  # at most one loop candidate per keyframe

    aruco_info = {
        "aruco_detected_keyframes": 0, "aruco_marker_observations": 0,
        "aruco_loop_candidates": 0, "aruco_loops_accepted": 0,
    }
    if use_aruco:
        marker_edges, aruco_info = _aruco_edges(session, ids, clouds, K, poses, cfg)
        for a, b, reg, edge_info, _, _ in marker_edges:
            graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(
                a, b, reg.transformation, edge_info, uncertain=True))

    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=cfg.icp_distance,
        edge_prune_threshold=0.25,
        preference_loop_closure=1.0,
        reference_node=0)
    o3d.pipelines.registration.global_optimization(
        graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option)
    optimized = np.stack([node.pose for node in graph.nodes])
    refined = _correction_interpolation(poses, ids, optimized)
    correction_m = np.linalg.norm(optimized[:, :3, 3] - poses[ids, :3, 3], axis=1)
    info = {
        "keyframes": int(len(ids)),
        "edges": int(len(graph.edges)),
        "loop_candidates": int(candidates),
        "loops_accepted": int(accepted),
        "consecutive_fitness_median": float(np.median(consecutive_fitness)),
        "consecutive_rmse_median_m": float(np.median(consecutive_rmse)),
        "correction_median_cm": float(np.median(correction_m) * 100),
        "correction_p95_cm": float(np.percentile(correction_m, 95) * 100),
        "runtime_s": float(time.time() - t0),
        **aruco_info,
    }
    return refined, info


def quality_frames(session: str, poses: np.ndarray, depth_max: float = 3.0) -> tuple[np.ndarray, dict]:
    """Select frames safe for fusion using pose jumps, blur and depth coverage."""
    n = len(poses)
    K = load_intrinsics(session)
    step = np.r_[0.0, np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)]
    blur = np.zeros(n)
    coverage = np.zeros(n)
    for i in range(n):
        gray = cv2.cvtColor(load_rgb(session, i), cv2.COLOR_RGB2GRAY)
        blur[i] = cv2.Laplacian(gray, cv2.CV_64F).var()
        d = load_depth(session, i)
        coverage[i] = np.mean((d > 0.1) & (d < depth_max))
    blur_floor = float(np.percentile(blur, 5))
    keep = np.all(np.isfinite(poses), axis=(1, 2))
    keep &= step < 0.10
    keep &= blur >= blur_floor
    keep &= coverage >= 0.20
    # Check only transitions that already look suspicious; this avoids an O(N) full reprojection pass.
    rejected_reprojection = []
    for i in np.where(step >= np.percentile(step, 97))[0]:
        if i == 0:
            continue
        err = reprojection_error(session, i - 1, i, K, poses, depth_max=depth_max)
        if err is not None and err > 0.03:
            keep[i] = False
            rejected_reprojection.append(int(i))
    return np.nonzero(keep)[0], {
        "kept": int(keep.sum()), "rejected": int((~keep).sum()),
        "blur_floor": blur_floor,
        "rejected_reprojection": rejected_reprojection,
    }


def mesh_depth_metrics(session: str, poses: np.ndarray, mesh_path: str,
                       sample_count: int = 30, pixel_stride: int = 8,
                       depth_max: float = 3.0) -> dict:
    """Raycast a mesh into sampled recorded views and compare z-depth."""
    K = load_intrinsics(session)
    legacy = o3d.io.read_triangle_mesh(mesh_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(legacy))
    errors, measured_count, predicted_count = [], 0, 0
    frame_ids = np.linspace(0, len(poses) - 1, sample_count).astype(int)
    h, w = int(K["height"]), int(K["width"])
    vv, uu = np.mgrid[0:h:pixel_stride, 0:w:pixel_stride]
    cam = np.stack([(uu - K["cx"]) / K["fx"],
                    (vv - K["cy"]) / K["fy"], np.ones_like(uu)], axis=-1).reshape(-1, 3)
    norm = np.linalg.norm(cam, axis=1)
    unit_cam = cam / norm[:, None]
    for frame in frame_ids:
        T = poses[frame]
        direction = unit_cam @ T[:3, :3].T
        origin = np.repeat(T[None, :3, 3], len(direction), axis=0)
        rays = np.concatenate([origin, direction], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        pred_z = hit / norm
        measured = load_depth(session, int(frame))[vv, uu].reshape(-1)
        valid_m = (measured > 0.1) & (measured < depth_max)
        valid_p = np.isfinite(pred_z) & (pred_z > 0.1) & (pred_z < depth_max)
        both = valid_m & valid_p
        measured_count += int(valid_m.sum())
        predicted_count += int(both.sum())
        errors.extend(np.abs(pred_z[both] - measured[both]).tolist())
    e = np.asarray(errors)
    return {
        "sampled_frames": int(len(frame_ids)),
        "compared_pixels": int(len(e)),
        "coverage": float(predicted_count / measured_count) if measured_count else 0.0,
        "depth_abs_median_cm": float(np.median(e) * 100) if len(e) else math.nan,
        "depth_abs_p90_cm": float(np.percentile(e, 90) * 100) if len(e) else math.nan,
        "depth_within_2cm": float(np.mean(e < 0.02)) if len(e) else 0.0,
        "depth_within_5cm": float(np.mean(e < 0.05)) if len(e) else 0.0,
        "vertices": int(len(legacy.vertices)),
        "triangles": int(len(legacy.triangles)),
    }

