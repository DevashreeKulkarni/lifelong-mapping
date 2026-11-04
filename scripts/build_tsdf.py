"""Build and visualize a TSDF VoxelBlockGrid for one or more sessions.

Examples:
  python scripts/build_tsdf.py sessions/S1 --max-depth 6.0
  python scripts/build_tsdf.py sessions/real_S2_test --poses rtabmap_poses.npy --max-depth 3.2 --weight-thr 3.0
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.mapping.tsdf import TSDFConfig, extract_surface_mesh, integrate_session


def save_topdown_render(mesh: o3d.geometry.TriangleMesh, out_path: str, title: str, is_real: bool = False):
    """Plot a high-resolution top-down view of the TSDF mesh vertices."""
    verts = np.asarray(mesh.vertices)
    colors = np.asarray(mesh.vertex_colors)
    if len(verts) == 0:
        return
    if colors.max() > 1.5:
        colors = colors / 255.0
    colors = np.clip(colors, 0.0, 1.0)

    floor_y = float(np.percentile(verts[:, 1], 5))
    # For real rooms, include the floor (floor_cut = -0.15m) so there are no black gaps on the floor,
    # while for Habitat sim, slice 5cm above the floor so furniture stands out against the dark background.
    floor_cut = -0.15 if is_real else 0.05
    max_h = 1.8 if is_real else 1.5
    mask = (verts[:, 1] > floor_y + floor_cut) & (verts[:, 1] < floor_y + max_h)
    v, c = verts[mask], colors[mask]
    order = np.argsort(v[:, 1])  # Draw lower points (floor) first, higher object surfaces on top

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_facecolor("#1b1b1b")
    ax.scatter(v[order, 0], v[order, 2], c=c[order], s=4.5 if is_real else 1.0, marker="s", linewidths=0)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="Paths to session folders, e.g. sessions/S1")
    ap.add_argument("--voxel-size", type=float, default=0.02, help="Voxel size in metres (default: 0.02 = 2cm)")
    ap.add_argument("--max-depth", type=float, default=3.5, help="Max depth in metres (default: 3.5m for real, use 6.0m for sim)")
    ap.add_argument("--weight-thr", type=float, default=3.0, help="Min TSDF observation weight to extract mesh")
    ap.add_argument("--every", type=int, default=1, help="Integrate every k-th frame (default: 1)")
    ap.add_argument("--poses", default="poses.npy", help="Pose file inside session folder (default: poses.npy)")
    ap.add_argument("--suffix", default="", help="Filename suffix for outputs (e.g. _rtabmap)")
    ap.add_argument("--view", action="store_true", help="Open interactive 3D Open3D window")
    args = ap.parse_args()

    cfg = TSDFConfig(
        voxel_size=args.voxel_size,
        depth_max=args.max_depth,
        weight_threshold=args.weight_thr,
        every_k_frames=args.every,
    )
    for sess in args.sessions:
        t0 = time.time()
        is_real = not os.path.exists(os.path.join(sess, "poses.npy"))
        vbg = integrate_session(sess, cfg=cfg, poses_file=args.poses)
        mesh = extract_surface_mesh(vbg, cfg=cfg, is_real=is_real)
        dt = time.time() - t0

        n_blocks = vbg.hashmap().size()
        weights = vbg.attribute("weight").numpy().reshape(-1)
        n_observed_voxels = int((weights > 0).sum())
        n_verts = len(mesh.vertices)
        n_tris = len(mesh.triangles)

        print(
            f"[{os.path.basename(sess)}] Done in {dt:.1f}s | "
            f"Blocks: {n_blocks:,} | Observed voxels: {n_observed_voxels:,} | "
            f"Mesh verts: {n_verts:,} | Triangles: {n_tris:,}"
        )

        mesh_path = os.path.join(sess, f"tsdf_mesh{args.suffix}.ply")
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        print(f"  -> Saved 3D mesh: {mesh_path}")

        is_real = not os.path.exists(os.path.join(sess, "poses.npy"))
        fig_path = os.path.join(sess, f"tsdf_topdown{args.suffix}.png")
        save_topdown_render(
            mesh,
            fig_path,
            title=f"TSDF Map ({os.path.basename(sess)}{args.suffix}): {n_verts:,} mesh verts ({args.voxel_size*100:.0f} cm)",
            is_real=is_real,
        )
        print(f"  -> Saved top-down view: {fig_path}")

        if args.view:
            o3d.visualization.draw_geometries([mesh], window_name=f"TSDF - {sess}")


if __name__ == "__main__":
    main()