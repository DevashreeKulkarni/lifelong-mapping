"""Session helpers shared by all stages.

Simulated sessions have ground-truth poses in poses.npy. Real sessions have RTAB-Map poses in
rtabmap_poses.npy (in that session's own frame; untracked frames are NaN). After cross-session alignment a
real session can also have poses_in_<REF>.npy (its poses expressed in the reference session's frame).
All pose files: (N, 4, 4) camera-to-world, OpenCV camera axes.
"""
from __future__ import annotations

import os

import numpy as np


def pose_file(session: str, poses_file: str | None = None) -> str:
    """Path of the pose file to use: the one asked for, else poses.npy, else rtabmap_poses.npy."""
    if poses_file:
        p = poses_file if os.path.isabs(poses_file) else os.path.join(session, poses_file)
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        return p
    for f in ("poses.npy", "rtabmap_poses.npy"):
        p = os.path.join(session, f)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"no poses.npy or rtabmap_poses.npy in {session}")


def load_poses(session: str, poses_file: str | None = None):
    """(poses (N,4,4), valid (N,) bool). Invalid = untracked frame (NaN pose)."""
    P = np.load(pose_file(session, poses_file))
    return P, np.all(np.isfinite(P), axis=(1, 2))


def has_ground_truth(session: str) -> bool:
    return os.path.exists(os.path.join(session, "poses.npy"))
