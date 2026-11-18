"""Stage 2: TSDF Volumetric Fusion using Open3D Tensor VoxelBlockGrid.

Includes real-sensor depth preprocessing (occlusion veil-point removal & median filtering)
and Taubin λ|μ surface fairing for clean RealSense D435/D455 reconstructions.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from collections.abc import Iterable

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c
from PIL import Image
from tqdm import tqdm


@dataclass
class TSDFConfig:
    voxel_size: float = 0.025          # 2.5 cm voxel resolution for real D435 (0.02 for sim)
    sdf_trunc_multiplier: float = 4.5  # Truncation distance = 4.5 * voxel_size (~11 cm smooths stereo jitter)
    block_resolution: int = 16         # Each spatial hash block is 16x16x16 voxels
    block_count: int = 50000           # Initial hash table capacity
    depth_scale: float = 1000.0        # Depth PNGs are uint16 in mm -> divide by 1000 for metres
    depth_max: float = 3.2             # Max depth in metres (3.2m for real D435, 6.0m for sim)
    weight_threshold: float = 3.0      # Minimum observation weight W(x) to extract surface
    min_cluster_triangles: int = 500   # Remove disconnected floating mesh shards (< 500 triangles)
    clean_depth_edges: bool = True     # Strip stereo veil/flying pixels at depth discontinuities
    taubin_iterations: int = 8         # Taubin λ|μ non-shrinking mesh smoothing iterations (0 to disable)
    every_k_frames: int = 1            # Fuse every k-th frame


def load_intrinsic_tensor(intrinsics_path: str) -> o3c.Tensor:
    """Load intrinsics.json into a 3x3 float64 Open3D Tensor."""
    with open(intrinsics_path) as f:
        K = json.load(f)
    return o3c.Tensor(
        [
            [float(K["fx"]), 0.0, float(K["cx"])],
            [0.0, float(K["fy"]), float(K["cy"])],
            [0.0, 0.0, 1.0],
        ],
        dtype=o3c.float64,
    )


def clean_realsense_depth(depth_mm: np.ndarray, max_grad_mm: int = 80) -> np.ndarray:
    """Remove stereo flying pixels ('veil points') at occlusion boundaries and smooth speckle noise.

    Math:
      At object boundaries (e.g. chair edge at 1.2m in front of wall at 2.5m), stereo block matching
      interpolates fake bridge pixels with huge spatial gradient ||∇D|| > 80 mm/pixel.
      Masking out pixels where morphological gradient (dilation - erosion) exceeds max_grad_mm
      eliminates the jagged spikes around furniture edges!
    """
    # 1. 3x3 median filter to suppress salt-and-pepper stereo matching noise
    d_med = cv2.medianBlur(depth_mm, 3)

    # 2. Compute local morphological gradient (max - min in a 3x3 window) to detect veil boundaries
    kernel = np.ones((3, 3), np.uint8)
    local_max = cv2.dilate(d_med, kernel)
    local_min = cv2.erode(d_med, kernel)
    grad = local_max.astype(np.int32) - local_min.astype(np.int32)

    # Invalidate boundary veil pixels and zero neighbors
    cleaned = d_med.copy()
    cleaned[(grad > max_grad_mm) | (local_min == 0)] = 0
    return cleaned


def integrate_session(
    session_dir: str,
    cfg: TSDFConfig = TSDFConfig(),
    poses_file: str = "poses.npy",
    show_progress: bool = True,
    frame_indices: Iterable[int] | None = None,
) -> o3d.t.geometry.VoxelBlockGrid:
    """Fuse RGB-D frames of a session into an Open3D Tensor VoxelBlockGrid.

    ``frame_indices`` can restrict integration to frames that passed an external
    quality check.  This is useful for real recordings where a single bad SLAM
    pose otherwise writes a duplicated wall permanently into the TSDF.
    """
    K_t = load_intrinsic_tensor(os.path.join(session_dir, "intrinsics.json"))
    poses_path = poses_file if os.path.isabs(poses_file) else os.path.join(session_dir, poses_file)
    if not os.path.exists(poses_path) and poses_file == "poses.npy":
        poses_path = os.path.join(session_dir, "rtabmap_poses.npy")
    poses_c2w = np.load(poses_path)
    is_real = not os.path.exists(os.path.join(session_dir, "poses.npy"))

    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=cfg.voxel_size,
        block_resolution=cfg.block_resolution,
        block_count=cfg.block_count,
        device=o3c.Device("CPU:0"),
    )

    if frame_indices is None:
        frame_indices = range(0, len(poses_c2w), cfg.every_k_frames)
    else:
        frame_indices = [int(i) for i in frame_indices
                         if 0 <= int(i) < len(poses_c2w) and int(i) % cfg.every_k_frames == 0]
    iterator = tqdm(frame_indices, desc=f"TSDF [{os.path.basename(session_dir)}]") if show_progress else frame_indices

    for i in iterator:
        T_c2w = poses_c2w[i]
        if not np.all(np.isfinite(T_c2w)):
            continue

        rgb_path = os.path.join(session_dir, "rgb", f"{i:06d}.png")
        depth_path = os.path.join(session_dir, "depth", f"{i:06d}.png")
        if not (os.path.exists(rgb_path) and os.path.exists(depth_path)):
            continue

        color_t = o3d.t.io.read_image(rgb_path)
        if is_real and cfg.clean_depth_edges:
            d_np = np.asarray(Image.open(depth_path), dtype=np.uint16)
            d_clean = clean_realsense_depth(d_np)
            depth_t = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(d_clean)))
        else:
            depth_t = o3d.t.io.read_image(depth_path)

        T_w2c = o3c.Tensor(np.linalg.inv(T_c2w), dtype=o3c.float64)

        frustum_block_coords = vbg.compute_unique_block_coordinates(
            depth_t, K_t, T_w2c, cfg.depth_scale, cfg.depth_max, cfg.sdf_trunc_multiplier
        )
        vbg.integrate(
            frustum_block_coords,
            depth_t,
            color_t,
            K_t,
            T_w2c,
            cfg.depth_scale,
            cfg.depth_max,
            cfg.sdf_trunc_multiplier,
        )

    return vbg


def extract_surface_mesh(vbg: o3d.t.geometry.VoxelBlockGrid, cfg: TSDFConfig = TSDFConfig(), is_real: bool = False) -> o3d.geometry.TriangleMesh:
    """Run Marching Cubes, remove small floating clusters, and apply Taubin non-shrinking fairing."""
    mesh = vbg.extract_triangle_mesh(weight_threshold=cfg.weight_threshold).to_legacy()
    if cfg.min_cluster_triangles > 0 and len(mesh.triangles) > 0:
        triangle_clusters, cluster_n_triangles, _ = mesh.cluster_connected_triangles()
        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        triangles_to_remove = cluster_n_triangles[triangle_clusters] < cfg.min_cluster_triangles
        mesh.remove_triangles_by_mask(triangles_to_remove)
        mesh.remove_unreferenced_vertices()

    if is_real and cfg.taubin_iterations > 0 and len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=cfg.taubin_iterations)

    mesh.compute_vertex_normals()
    return mesh
