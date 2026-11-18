"""Cross-session alignment from relocalisation results (no ground truth needed).

Each accepted query frame q gives two poses of the same camera:
  T_ref_q : its pose in the reference map's frame (from our relocaliser)
  T_own_q : its pose in its own session's frame (from RTAB-Map)
so it implies a whole-session transform  T_ref<-own = T_ref_q @ inv(T_own_q).
If relocalisation and both RTAB-Map trajectories are right, every accepted frame implies the same transform.
The consensus transform aligns the sessions, and each frame's disagreement with it is a proxy for its pose error.
"""
from __future__ import annotations

import numpy as np


def implied_transform(T_ref_q: np.ndarray, T_own_q: np.ndarray) -> np.ndarray:
    return T_ref_q @ np.linalg.inv(T_own_q)


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def transform_gap(Ta: np.ndarray, Tb: np.ndarray, pts: np.ndarray):
    """How differently two transforms place a set of points: (mean distance in m, rotation difference in deg)."""
    pa = pts @ Ta[:3, :3].T + Ta[:3, 3]
    pb = pts @ Tb[:3, :3].T + Tb[:3, 3]
    return float(np.linalg.norm(pa - pb, axis=1).mean()), rot_angle_deg(Ta[:3, :3].T @ Tb[:3, :3])


def mean_transform(Ts: list[np.ndarray], pts: np.ndarray) -> np.ndarray:
    """Average rigid transform: rotation = nearest rotation to the summed rotations (SVD); translation chosen so the
    averaged transform places `pts` as close as possible, on average, to where the individual transforms put them."""
    M = sum(T[:3, :3] for T in Ts)
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    targets = np.mean([pts @ T[:3, :3].T + T[:3, 3] for T in Ts], axis=0)
    t = (targets - pts @ R.T).mean(axis=0)
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, t
    return out


def consensus(Ts: list[np.ndarray], pts: np.ndarray, t_tol: float = 0.15, r_tol: float = 5.0):
    """RANSAC-style consensus over candidate transforms.

    Each candidate is scored by how many others agree with it (place `pts` within t_tol on average and rotate
    within r_tol). The largest agreeing group is averaged. Returns (T, inlier mask, per-candidate (dist, deg) to T).
    """
    n = len(Ts)
    if n == 0:
        return None, np.zeros(0, bool), np.zeros((0, 2))
    agree = np.zeros((n, n), bool)
    for i in range(n):
        for j in range(n):
            d, r = transform_gap(Ts[i], Ts[j], pts)
            agree[i, j] = d < t_tol and r < r_tol
    best = int(np.argmax(agree.sum(axis=1)))
    inl = agree[best].copy()
    T = mean_transform([Ts[k] for k in np.nonzero(inl)[0]], pts)
    gaps = np.array([transform_gap(T, Tk, pts) for Tk in Ts])
    inl = (gaps[:, 0] < t_tol) & (gaps[:, 1] < r_tol)  # re-test against the averaged transform
    if inl.any():
        T = mean_transform([Ts[k] for k in np.nonzero(inl)[0]], pts)
        gaps = np.array([transform_gap(T, Tk, pts) for Tk in Ts])
    return T, inl, gaps


def gravity_tilt_deg(T: np.ndarray, up=(0.0, 1.0, 0.0)) -> float:
    """Both sessions are levelled so +y is up; a correct alignment is then a pure turn about y. Returns the tilt."""
    u = np.asarray(up, float)
    return float(np.degrees(np.arccos(np.clip((T[:3, :3] @ u) @ u, -1.0, 1.0))))


def icp_refine(src: np.ndarray, dst: np.ndarray, T_init: np.ndarray, voxel: float = 0.05,
               max_dists=(0.20, 0.10, 0.05)):
    """Point-to-plane ICP of src (query surface, own frame) onto dst (reference surface), coarse to fine.

    Returns (T, fitness, inlier_rmse): T maps src into dst's frame; fitness = share of src points with a
    reference point within the final max distance; rmse = their residual.
    """
    import open3d as o3d

    def cloud(p):
        c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64))).voxel_down_sample(voxel)
        c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 3, max_nn=30))
        return c

    s, d = cloud(src), cloud(dst)
    T = T_init.copy()
    reg = None
    for md in max_dists:
        reg = o3d.pipelines.registration.registration_icp(
            s, d, md, T, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50))
        T = reg.transformation
    return np.asarray(T), float(reg.fitness), float(reg.inlier_rmse)
