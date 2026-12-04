"""Pose-uncertainty helpers used by conservative change decisions."""
from __future__ import annotations

import json
import os

import numpy as np


def load_pose_uncertainty(session: str, n_frames: int, cfg: dict) -> np.ndarray:
    """Return per-frame [translation_sigma_m, rotation_sigma_deg].

    Accepted formats are ``pose_uncertainty.npy`` (N x 2) or JSON with a ``frames`` mapping.
    Exact-pose Habitat sessions default to zeros, preserving the original thresholds.
    """
    explicit = cfg.get("pose_uncertainty_file")
    npy = (
        explicit if explicit and explicit.endswith(".npy")
        else None if explicit
        else os.path.join(session, "pose_uncertainty.npy")
    )
    if npy and os.path.exists(npy):
        arr = np.asarray(np.load(npy), dtype=np.float64)
        if arr.shape != (n_frames, 2):
            raise ValueError(f"{npy} must have shape ({n_frames}, 2), got {arr.shape}")
        return arr
    js = explicit if explicit and explicit.endswith(".json") else os.path.join(session, "pose_uncertainty.json")
    base = np.tile([float(cfg.get("pose_translation_sigma_m", 0.0)),
                    float(cfg.get("pose_rotation_sigma_deg", 0.0))], (n_frames, 1))
    if os.path.exists(js):
        with open(js) as f:
            data = json.load(f)
        for key, value in data.get("frames", data).items():
            i = int(key)
            if 0 <= i < n_frames:
                if isinstance(value, dict) and not value.get("accepted", True):
                    continue
                base[i] = [
                    value["translation_sigma_m"],
                    value["rotation_sigma_deg"],
                ]
    return base


def positional_sigma(depth_m: np.ndarray, translation_sigma_m: float,
                     rotation_sigma_deg: float) -> np.ndarray:
    """First-order position uncertainty at a surface depth."""
    return translation_sigma_m + np.asarray(depth_m) * np.deg2rad(rotation_sigma_deg)


def adaptive_margins(depth_m: np.ndarray, cfg: dict, uncertainty: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scale = float(cfg.get("uncertainty_sigma_scale", 2.0))
    sigma = positional_sigma(depth_m, float(uncertainty[0]), float(uncertainty[1]))
    return cfg["free_margin"] + scale * sigma, cfg["occ_tol"] + scale * sigma


def proxy_from_localisation(inliers: int, consistency: float) -> dict:
    """Conservative uncertainty proxy when a full pose covariance is unavailable.

    This is explicitly a proxy, not a calibrated covariance.  It decreases with geometric
    support and increases when the depth verification score is poor.
    """
    support = max(int(inliers), 1) ** 0.5
    consistency = float(np.clip(consistency if np.isfinite(consistency) else 0.0, 0.0, 1.0))
    return {
        "translation_sigma_m": float(max(0.01, 0.10 / support + 0.10 * (1.0 - consistency))),
        "rotation_sigma_deg": float(max(0.5, 8.0 / support + 5.0 * (1.0 - consistency))),
        "source": "inlier-depth-consistency proxy",
    }
