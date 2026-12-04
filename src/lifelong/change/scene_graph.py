"""Lightweight object scene graphs and robust object-level alignment.

Nodes come from Habitat instance-labelled RGB-D observations.  Edges capture nearby-object
geometry.  Matching uses persistent object identities and RANSAC so moved objects become
outliers rather than corrupting the session alignment.
"""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image

from .instances import load_instance_map


def build_scene_graph(session: str, every: int = 5, stride: int = 4,
                      edge_distance: float = 2.5, max_points_per_object: int = 20_000) -> dict:
    mapping = load_instance_map(session)
    if not mapping:
        raise FileNotFoundError(f"{session} has no instance_map.json; re-record it with instance IDs enabled")
    with open(os.path.join(session, "intrinsics.json")) as f:
        K = json.load(f)
    poses = np.load(os.path.join(session, "poses.npy"))
    samples: dict[int, list[np.ndarray]] = {i: [] for i in mapping}
    observations = {i: 0 for i in mapping}
    for frame in range(0, len(poses), every):
        ipath = os.path.join(session, "instance", f"{frame:06d}.png")
        if not os.path.exists(ipath):
            continue
        inst = np.asarray(Image.open(ipath), dtype=np.int64)[::stride, ::stride]
        depth = np.asarray(Image.open(os.path.join(session, "depth", f"{frame:06d}.png")),
                           dtype=np.float32)[::stride, ::stride] / 1000.0
        vv, uu = np.mgrid[0:inst.shape[0], 0:inst.shape[1]]
        u, v = uu * stride, vv * stride
        T = poses[frame]
        for instance_id in np.unique(inst):
            instance_id = int(instance_id)
            if instance_id not in mapping:
                continue
            mask = (inst == instance_id) & (depth > 0.1) & (depth < 8.0)
            if not np.any(mask):
                continue
            z = depth[mask]
            pc = np.stack([(u[mask] - K["cx"]) * z / K["fx"],
                           (v[mask] - K["cy"]) * z / K["fy"], z], axis=1)
            samples[instance_id].append(pc @ T[:3, :3].T + T[:3, 3])
            observations[instance_id] += 1
    nodes = []
    for instance_id, chunks in samples.items():
        if not chunks:
            continue
        points = np.concatenate(chunks)
        if len(points) > max_points_per_object:
            take = np.linspace(0, len(points) - 1, max_points_per_object).astype(int)
            points = points[take]
        lo, hi = points.min(axis=0), points.max(axis=0)
        nodes.append({"id": instance_id, "object": mapping[instance_id]["object"],
                      "centroid": points.mean(axis=0).round(5).tolist(),
                      "bbox_min": lo.round(5).tolist(), "bbox_max": hi.round(5).tolist(),
                      "observations": observations[instance_id], "points": len(points),
                      "stability": 0.5})
    edges = []
    for i, a in enumerate(nodes):
        ca = np.asarray(a["centroid"])
        for b in nodes[i + 1:]:
            cb = np.asarray(b["centroid"])
            delta = cb - ca
            distance = float(np.linalg.norm(delta))
            if distance <= edge_distance:
                edges.append({"source": a["object"], "target": b["object"], "relation": "near",
                              "distance": round(distance, 5), "delta": delta.round(5).tolist()})
    return {"session": os.path.basename(os.path.normpath(session)), "nodes": nodes, "edges": edges,
            "parameters": {"every": every, "stride": stride, "edge_distance": edge_distance}}


def save_scene_graph(graph: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(graph, f, indent=2)


def _non_collinear(points: np.ndarray, eps: float = 1e-6) -> bool:
    """Whether 3-D anchor points span at least a plane (the minimum for rigid rotation)."""
    points = np.asarray(points, dtype=np.float64)
    return len(points) >= 3 and np.linalg.matrix_rank(points - points.mean(axis=0), tol=eps) >= 2


def _rigid_fit(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Least-squares transform mapping query points into the reference frame."""
    T = np.eye(4)
    if len(query) == 0:
        return T
    if len(query) < 3:
        T[:3, 3] = np.mean(reference - query, axis=0)
        return T
    cq, cr = query.mean(axis=0), reference.mean(axis=0)
    U, _, Vt = np.linalg.svd((query - cq).T @ (reference - cr))
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    T[:3, :3] = R
    T[:3, 3] = cr - R @ cq
    return T


def match_scene_graphs(reference: dict, query: dict, inlier_threshold: float = 0.20,
                       iterations: int = 500, seed: int = 0) -> dict:
    """Robustly align two graphs using common object identities.

    Common objects inconsistent with the dominant transform are returned as change candidates.
    Objects present in only one graph are returned as added/removed candidates.
    """
    ref = {n["object"]: np.asarray(n["centroid"], dtype=float) for n in reference["nodes"]}
    qry = {n["object"]: np.asarray(n["centroid"], dtype=float) for n in query["nodes"]}
    common = sorted(set(ref) & set(qry))
    if len(common) < 3:
        return {"success": False, "reason": "fewer than three common object identities",
                "transform": np.eye(4).tolist(),
                "inliers": [], "moved_candidates": [], "removed_candidates": sorted(set(ref)),
                "added_candidates": sorted(set(qry)), "translation_sigma_m": float("inf"),
                "rotation_sigma_deg": float("inf")}
    A = np.stack([qry[k] for k in common])
    B = np.stack([ref[k] for k in common])
    if not _non_collinear(A) or not _non_collinear(B):
        return {"success": False, "reason": "common anchors are collinear or geometrically degenerate",
                "transform": np.eye(4).tolist(), "common_objects": common, "inliers": [],
                "moved_candidates": [], "removed_candidates": sorted(set(ref) - set(qry)),
                "added_candidates": sorted(set(qry) - set(ref)), "translation_sigma_m": float("inf"),
                "rotation_sigma_deg": float("inf")}
    rng = np.random.default_rng(seed)
    best = None
    sample_size = 3
    for _ in range(iterations):
        ids = rng.choice(len(common), sample_size, False)
        if not _non_collinear(A[ids]) or not _non_collinear(B[ids]):
            continue
        T = _rigid_fit(A[ids], B[ids])
        pred = A @ T[:3, :3].T + T[:3, 3]
        residual = np.linalg.norm(pred - B, axis=1)
        inliers = residual <= inlier_threshold
        score = (int(inliers.sum()), -float(residual[inliers].mean()) if inliers.any() else -np.inf)
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or int(best[1].sum()) < 3:
        return {"success": False, "reason": "RANSAC found fewer than three non-collinear anchors",
                "transform": np.eye(4).tolist(), "common_objects": common, "inliers": [],
                "moved_candidates": common, "removed_candidates": sorted(set(ref) - set(qry)),
                "added_candidates": sorted(set(qry) - set(ref)), "translation_sigma_m": float("inf"),
                "rotation_sigma_deg": float("inf")}
    inliers = best[1]
    T = _rigid_fit(A[inliers], B[inliers]) if inliers.any() else np.eye(4)
    pred = A @ T[:3, :3].T + T[:3, 3]
    residual = np.linalg.norm(pred - B, axis=1)
    inliers = residual <= inlier_threshold
    valid_inliers = inliers & (residual <= inlier_threshold)
    if int(valid_inliers.sum()) < 3 or not _non_collinear(A[valid_inliers]) or not _non_collinear(B[valid_inliers]):
        return {"success": False, "reason": "final consensus is geometrically underconstrained",
                "transform": np.eye(4).tolist(), "common_objects": common, "inliers": [],
                "moved_candidates": common, "removed_candidates": sorted(set(ref) - set(qry)),
                "added_candidates": sorted(set(qry) - set(ref)), "translation_sigma_m": float("inf"),
                "rotation_sigma_deg": float("inf")}
    inliers = valid_inliers
    rmse = float(np.sqrt(np.mean(residual[inliers] ** 2)))
    baseline = float(np.sqrt(np.mean(np.sum((A[inliers] - A[inliers].mean(axis=0)) ** 2, axis=1))))
    rotation_sigma = float(np.degrees(np.arctan2(rmse, max(baseline, 1e-3))))
    return {
        "success": True, "transform": T.round(8).tolist(),
        "common_objects": common, "inliers": [k for k, ok in zip(common, inliers) if ok],
        "moved_candidates": [k for k, ok in zip(common, inliers) if not ok],
        "removed_candidates": sorted(set(ref) - set(qry)), "added_candidates": sorted(set(qry) - set(ref)),
        "residuals_m": {k: round(float(r), 5) for k, r in zip(common, residual)},
        "alignment_rmse_m": rmse, "translation_sigma_m": rmse,
        "rotation_sigma_deg": rotation_sigma,
        "uncertainty_source": "alignment residual divided by anchor baseline; heuristic, not covariance",
    }
