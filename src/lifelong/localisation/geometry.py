"""Geometry for relocalisation (numpy + OpenCV only, no torch).

Conventions (same as the session folders):
  poses are 4x4 camera-to-world, camera axes OpenCV (x right, y down, z forward), world = Habitat world.
"""
from __future__ import annotations

import cv2
import numpy as np


def K_matrix(K: dict) -> np.ndarray:
    return np.array([[K["fx"], 0, K["cx"]], [0, K["fy"], K["cy"]], [0, 0, 1]], dtype=np.float64)


def lift_keypoints(kpts: np.ndarray, depth_m: np.ndarray, K: dict, T_c2w: np.ndarray,
                   dmin: float = 0.1, dmax: float = 8.0):
    """3D world points for 2D keypoints using the keyframe's depth and pose.

    Returns (xyz_world (N,3), valid (N,) bool). Invalid where depth is missing or out of range.
    """
    u = np.clip(np.round(kpts[:, 0]).astype(int), 0, depth_m.shape[1] - 1)
    v = np.clip(np.round(kpts[:, 1]).astype(int), 0, depth_m.shape[0] - 1)
    z = depth_m[v, u]
    valid = (z > dmin) & (z < dmax)
    x = (kpts[:, 0] - K["cx"]) * z / K["fx"]
    y = (kpts[:, 1] - K["cy"]) * z / K["fy"]
    pc = np.stack([x, y, z], axis=1)
    xyz = pc @ T_c2w[:3, :3].T + T_c2w[:3, 3]
    return xyz, valid


def pnp(pts3d: np.ndarray, pts2d: np.ndarray, K: np.ndarray, reproj_px: float = 4.0, iters: int = 2000):
    """Robust absolute pose from 3D world points and their 2D query pixels.

    Returns (T_c2w 4x4, n_inliers) or (None, 0). PnP gives world-to-camera; we invert it here,
    so the returned pose is directly comparable with poses.npy.
    """
    if len(pts3d) < 6:
        return None, 0
    ok, rvec, tvec, inl = cv2.solvePnPRansac(
        pts3d.astype(np.float64), pts2d.astype(np.float64), K, None,
        iterationsCount=iters, reprojectionError=reproj_px, confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inl is None or len(inl) < 6:
        return None, 0
    inl = inl[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(pts3d[inl].astype(np.float64), pts2d[inl].astype(np.float64), K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    T_w2c = np.eye(4)
    T_w2c[:3, :3] = R
    T_w2c[:3, 3] = tvec[:, 0]
    return np.linalg.inv(T_w2c), int(len(inl))


def depth_consistency(T_q: np.ndarray, q_depth: np.ndarray, kf_depth: np.ndarray, T_kf: np.ndarray, K: dict,
                      tol: float = 0.05, stride: int = 8, min_overlap: int = 100) -> float:
    """How well the query's depth, placed in the world with the estimated pose T_q, agrees with a keyframe.

    Each sampled query point is projected into the keyframe and compared with the keyframe's depth there:
      consistent  |dz| < tol                      (same surface)
      violation   point lies in front of what the keyframe saw (it saw empty space there)
      occluded    point lies behind the keyframe's surface (neutral, not counted)
    Returns consistent / (consistent + violation), or 0 if the views barely overlap.
    """
    h, w = q_depth.shape
    v, u = np.mgrid[0:h:stride, 0:w:stride]
    z = q_depth[v, u]
    m = (z > 0.1) & (z < 8.0)
    u, v, z = u[m], v[m], z[m]
    pc = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], axis=1)
    pw = pc @ T_q[:3, :3].T + T_q[:3, 3]
    pk = (pw - T_kf[:3, 3]) @ T_kf[:3, :3]
    zk = pk[:, 2]
    ok = zk > 0.1
    uk = np.round(pk[ok, 0] / zk[ok] * K["fx"] + K["cx"]).astype(int)
    vk = np.round(pk[ok, 1] / zk[ok] * K["fy"] + K["cy"]).astype(int)
    zk = zk[ok]
    inb = (uk >= 0) & (uk < kf_depth.shape[1]) & (vk >= 0) & (vk < kf_depth.shape[0])
    zs = kf_depth[vk[inb], uk[inb]]
    zp = zk[inb]
    valid = zs > 0.1
    zs, zp = zs[valid], zp[valid]
    cons = np.abs(zp - zs) < tol
    viol = zp < zs - tol
    n = int(cons.sum() + viol.sum())
    return float(cons.sum() / n) if n >= min_overlap else 0.0


def pose_error(T_est: np.ndarray, T_gt: np.ndarray):
    """(translation error in metres, rotation error in degrees) between two camera-to-world poses."""
    t_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
    R = T_est[:3, :3].T @ T_gt[:3, :3]
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    return t_err, float(np.degrees(np.arccos(c)))
