"""Pose conventions.

World frame: Habitat world (y up). It is shared by all sessions.
Camera frame stored in poses.npy: OpenCV / Open3D (x right, y down, z forward).
Habitat camera frame: x right, y up, looking down -z.
"""
import numpy as np
import quaternion  # numpy-quaternion, installed with habitat-sim

# Right-multiplying a Habitat camera-to-world by this gives an OpenCV camera-to-world.
HAB_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def habitat_c2w(position, rotation) -> np.ndarray:
    """4x4 camera-to-world from a Habitat sensor state (position, np.quaternion)."""
    T = np.eye(4)
    T[:3, :3] = quaternion.as_rotation_matrix(rotation)
    T[:3, 3] = np.asarray(position, dtype=np.float64)
    return T


def to_opencv_cam(c2w_habitat: np.ndarray) -> np.ndarray:
    return c2w_habitat @ HAB_TO_CV
