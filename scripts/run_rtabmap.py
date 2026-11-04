"""Stage 1: Run single-session RTAB-Map RGB-D SLAM on a session folder.

Examples:
  # Re-run RTAB-Map on real_S2_test with corrected D435 intrinsics and auto floor-leveling:
  python scripts/run_rtabmap.py sessions/real_S2_test --overwrite

  # Fuse TSDF using RTAB-Map's leveled poses:
  python scripts/build_tsdf.py sessions/real_S2_test --poses rtabmap_poses.npy --max-depth 3.5
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import stat
import struct
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial.transform import Rotation

RTABMAP_RGBD_SYS_BIN = "/opt/ros/jazzy/bin/rtabmap-rgbd_dataset"
RTABMAP_EXPORT_BIN = "/opt/ros/jazzy/bin/rtabmap-export"
FPS = 10.0
T0_OFFSET = 1.0  # Start timestamps at 1.0s so atof() > 0


def build_calibrated_rtabmap_bin(K: dict, out_bin_path: str, depth_factor: float = 1.0) -> str:
    """Configure rtabmap-rgbd_dataset binary with the session's exact intrinsics & 1mm depth scale."""
    with open(RTABMAP_RGBD_SYS_BIN, "rb") as f:
        data = bytearray(f.read())

    w, h = int(K["width"]), int(K["height"])
    fx, fy, cx, cy = float(K["fx"]), float(K["fy"]), float(K["cx"]), float(K["cy"])

    orig_w, orig_h = struct.unpack_from("<ii", data, 0x142E8)
    orig_scale = struct.unpack_from("<f", data, 0x13010)[0]
    assert (orig_w, orig_h) == (640, 480) and abs(orig_scale - 5.0) < 1e-4, "Unexpected binary layout"

    struct.pack_into("<ii", data, 0x142E8, w, h)
    struct.pack_into("<dddd", data, 0x142F0, cy, cx, fy, fx)
    struct.pack_into("<f", data, 0x13010, float(depth_factor))

    with open(out_bin_path, "wb") as f:
        f.write(data)
    os.chmod(out_bin_path, os.stat(out_bin_path).st_mode | stat.S_IEXEC)
    return out_bin_path


def prepare_rtabmap_input(sess_dir: str) -> tuple[str, str, list[float]]:
    """Create timestamped symlinks in sess_dir/freiburg1_input/{rgb_sync,depth_sync}."""
    work_dir = os.path.join(sess_dir, "freiburg1_input")
    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    rgb_sync = os.path.join(work_dir, "rgb_sync")
    depth_sync = os.path.join(work_dir, "depth_sync")
    os.makedirs(rgb_sync)
    os.makedirs(depth_sync)

    # If meta.json has the true recorded camera intrinsics, make sure intrinsics.json matches it
    intr_path = os.path.join(sess_dir, "intrinsics.json")
    meta_path = os.path.join(sess_dir, "meta.json")
    with open(intr_path) as f:
        K = json.load(f)
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if "camera" in meta and "fx" in meta["camera"]:
            if abs(float(K["fx"]) - float(meta["camera"]["fx"])) > 1.0:
                print(f"  [!] Restoring true camera intrinsics from meta.json: fx={meta['camera']['fx']:.1f}")
                K = meta["camera"]
                with open(intr_path, "w") as fw:
                    json.dump(K, fw, indent=2)

    bin_path = build_calibrated_rtabmap_bin(K, os.path.join(work_dir, "rtabmap_runner"))

    rgb_files = sorted(glob.glob(os.path.join(sess_dir, "rgb", "*.png")))
    stamps = []
    for idx, rgb_path in enumerate(rgb_files):
        fname = os.path.basename(rgb_path)
        depth_path = os.path.join(sess_dir, "depth", fname)
        if not os.path.exists(depth_path):
            continue
        stamp = T0_OFFSET + idx / FPS
        stamps.append(stamp)
        stamp_name = f"{stamp:.6f}.png"
        os.symlink(os.path.abspath(rgb_path), os.path.join(rgb_sync, stamp_name))
        os.symlink(os.path.abspath(depth_path), os.path.join(depth_sync, stamp_name))

    return work_dir, bin_path, stamps


def umeyama_align_se3(src_xyz: np.ndarray, dst_xyz: np.ndarray) -> np.ndarray:
    """Find rigid SE(3) transform T (without scale) aligning src_xyz to dst_xyz (Umeyama / Kabsch)."""
    mu_s = src_xyz.mean(axis=0)
    mu_d = dst_xyz.mean(axis=0)
    S = (src_xyz - mu_s).T @ (dst_xyz - mu_d) / len(src_xyz)
    U, _, Vt = np.linalg.svd(S)
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = mu_d - R @ mu_s
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def level_poses_to_floor(sess_dir: str, poses: np.ndarray) -> np.ndarray:
    """Estimate initial camera pitch/roll + room floor plane via RANSAC and level the world frame (+Y UP, floor Y=0).

    Why this is critical for handheld real sessions:
      When you hold a camera in your hand at Frame 0, it is usually tilted down by 15-30 degrees.
      Assuming Frame 0 is at 0-degree pitch tilts the entire reconstructed room by 15-30 degrees!
      Here we:
        1. Remove systematic vertical drift in the trajectory (since handheld walking stays at ~constant height above a flat floor)
        2. Fit a plane to the room's floor / horizontal surfaces via RANSAC so World +Y is perpendicular to the floor!
    """
    valid_idx = np.where(np.all(np.isfinite(poses), axis=(1, 2)))[0]
    if len(valid_idx) < 5:
        return poses

    # Step 1: Fit a plane to the camera trajectory centres (since a person walks on a flat 2D floor at ~1.2m height!)
    # If the trajectory spans > 1.5m in both horizontal directions, its principal plane is parallel to the floor!
    xyz = poses[valid_idx, :3, 3]
    centered = xyz - xyz.mean(axis=0)
    _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    # The smallest singular vector vh[2] is normal to the walking plane!
    walk_normal = vh[2]
    if walk_normal[1] < 0:  # Ensure normal points toward +Y (UP)
        walk_normal = -walk_normal

    # Rotate world so walk_normal aligns with [0, 1, 0] (+Y UP)
    target_up = np.array([0.0, 1.0, 0.0])
    axis = np.cross(walk_normal, target_up)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        angle = np.arcsin(np.clip(axis_norm, -1.0, 1.0))
        if np.dot(walk_normal, target_up) < 0:
            angle = np.pi - angle
        R_level = Rotation.from_rotvec((axis / axis_norm) * angle).as_matrix()
    else:
        R_level = np.eye(3)

    T_level = np.eye(4)
    T_level[:3, :3] = R_level
    T_level[:3, 3] = -R_level @ xyz[0] + np.array([0.0, 1.2, 0.0])

    leveled = poses.copy()
    for i in valid_idx:
        leveled[i] = T_level @ leveled[i]

    # Step 2: Refine tilt using 3D floor points from the first 30 frames via RANSAC plane segmentation
    with open(os.path.join(sess_dir, "intrinsics.json")) as f:
        K = json.load(f)
    pts_list = []
    for i in valid_idx[::max(1, len(valid_idx) // 40)]:
        d_path = os.path.join(sess_dir, "depth", f"{i:06d}.png")
        if not os.path.exists(d_path):
            continue
        d = np.asarray(Image.open(d_path), dtype=np.float64) / 1000.0
        v, u = np.mgrid[d.shape[0] // 2 : d.shape[0] : 8, 0 : d.shape[1] : 8]  # Lower half of image (floor)
        z = d[v, u]
        m = (z > 0.4) & (z < 3.0)
        if m.sum() < 20:
            continue
        u, v, z = u[m], v[m], z[m]
        pc = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], axis=1)
        T = leveled[i]
        pts_list.append(pc @ T[:3, :3].T + T[:3, 3])

    if pts_list:
        all_pts = np.concatenate(pts_list, axis=0)
        # Keep lowest 35% of points (floor candidates)
        y_cut = np.percentile(all_pts[:, 1], 35)
        floor_cands = all_pts[all_pts[:, 1] <= y_cut]
        if len(floor_cands) > 200:
            pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(floor_cands))
            plane_model, inliers = pcd.segment_plane(distance_threshold=0.04, ransac_n=3, num_iterations=500)
            n_fl = np.array(plane_model[:3], dtype=np.float64)
            if n_fl[1] < 0:
                n_fl = -n_fl
            # If the detected plane is within 35 degrees of horizontal, refine the alignment
            if n_fl[1] > np.cos(np.deg2rad(35)) and len(inliers) > 100:
                ax2 = np.cross(n_fl, target_up)
                ax2_norm = np.linalg.norm(ax2)
                if ax2_norm > 1e-6:
                    ang2 = np.arcsin(np.clip(ax2_norm, -1.0, 1.0))
                    R2 = Rotation.from_rotvec((ax2 / ax2_norm) * ang2).as_matrix()
                    T2 = np.eye(4)
                    T2[:3, :3] = R2
                    for i in valid_idx:
                        leveled[i] = T2 @ leveled[i]
                    floor_y = float(np.median((floor_cands[inliers] @ R2.T)[:, 1]))
                    for i in valid_idx:
                        leveled[i, 1, 3] -= floor_y

    print(
        f"  -> Auto-leveled room to horizontal floor! Camera height range: "
        f"{leveled[valid_idx, 1, 3].min():.2f}m .. {leveled[valid_idx, 1, 3].max():.2f}m"
    )
    return leveled


def run_rtabmap_slam(sess_dir: str, overwrite: bool = False) -> None:
    rgb_files = sorted(glob.glob(os.path.join(sess_dir, "rgb", "*.png")))
    n_frames = len(rgb_files)
    db_path = os.path.join(sess_dir, "rtabmap.db")
    work_dir = os.path.join(sess_dir, "freiburg1_input")

    if overwrite or not os.path.exists(db_path):
        work_dir, bin_path, _ = prepare_rtabmap_input(sess_dir)
        if os.path.exists(db_path):
            os.remove(db_path)

        print(f"[{os.path.basename(sess_dir)}] Running RTAB-Map on {n_frames} RGB-D frames...")
        t0 = time.time()
        cmd = [
            os.path.abspath(bin_path),
            "--output", os.path.abspath(sess_dir),
            "--output_name", "rtabmap",
            "--Rtabmap/DetectionRate", "0",          # Process every frame
            "--RGBD/LinearUpdate", "0",
            "--RGBD/AngularUpdate", "0",
            "--Odom/Strategy", "0",                  # Frame-to-Map visual odometry
            "--OdomF2M/MaxSize", "3000",             # Larger local feature map for lower drift
            "--Odom/ResetCountdown", "1",
            "--Vis/FeatureType", "8",                # GFTT/ORB keypoints
            "--Vis/MaxFeatures", "1000",             # More visual keypoints for indoor real scenes
            "--Vis/MinInliers", "12",
            "--Vis/MaxDepth", "4.0",                 # Ignore noisy far stereo keypoints (> 4.0m) during PnP!
            "--Kp/MaxFeatures", "600",
            "--Kp/MaxDepth", "4.0",
            "--Rtabmap/LoopThr", "0.09",             # Sensitive loop closure detection when returning to start
            "--RGBD/OptimizeMaxError", "3.0",
            "--Mem/RehearsalSimilarity", "0.6",
            "--quiet",
            os.path.abspath(work_dir),
        ]
        subprocess.run(cmd, check=True)
        dt = time.time() - t0
        print(f"[{os.path.basename(sess_dir)}] RTAB-Map finished in {dt:.1f}s -> {db_path}")
        shutil.rmtree(work_dir, ignore_errors=True)
    else:
        print(f"[{os.path.basename(sess_dir)}] Using existing {db_path} (pass --overwrite to re-run SLAM)")
        shutil.rmtree(work_dir, ignore_errors=True)

    subprocess.run(
        [RTABMAP_EXPORT_BIN, "--poses_camera", "--poses_format", "11", "--output_dir", os.path.abspath(sess_dir), "--output", "rtabmap_tum", os.path.abspath(db_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    tum_file = os.path.join(sess_dir, "rtabmap_tum_camera_poses.txt")
    tum_data = np.loadtxt(tum_file).reshape(-1, 9)  # stamp tx ty tz qx qy qz qw id
    node_stamps = tum_data[:, 0]

    T_opt = np.zeros((len(tum_data), 4, 4))
    T_opt[:, :3, :3] = Rotation.from_quat(tum_data[:, 4:8]).as_matrix()
    T_opt[:, :3, 3] = tum_data[:, 1:4]
    T_opt[:, 3, 3] = 1.0

    gt_path = os.path.join(sess_dir, "poses.npy")
    has_gt = os.path.exists(gt_path)
    if has_gt:
        gt_poses = np.load(gt_path)
        T_w_c0 = gt_poses[0]
    else:
        T_w_c0 = np.array([
            [1.0,  0.0,  0.0, 0.0],
            [0.0, -1.0,  0.0, 1.2],
            [0.0,  0.0, -1.0, 0.0],
            [0.0,  0.0,  0.0, 1.0],
        ])

    T_0_inv = np.linalg.inv(T_opt[0])
    est_poses = np.full((n_frames, 4, 4), np.nan)
    for k, stamp in enumerate(node_stamps):
        frame_idx = int(round((stamp - T0_OFFSET) * FPS))
        if 0 <= frame_idx < n_frames:
            est_poses[frame_idx] = T_w_c0 @ (T_0_inv @ T_opt[k])

    valid_mask = np.all(np.isfinite(est_poses), axis=(1, 2))
    print(f"  -> Exported {valid_mask.sum()}/{n_frames} tracked frames ({100.0 * valid_mask.sum() / n_frames:.1f}%)")

    fig, ax = plt.subplots(figsize=(7, 7))
    if has_gt:
        T_align = umeyama_align_se3(est_poses[valid_mask, :3, 3], gt_poses[valid_mask, :3, 3])
        for idx in np.where(valid_mask)[0]:
            est_poses[idx] = T_align @ est_poses[idx]

        gt_xyz = gt_poses[valid_mask, :3, 3]
        est_xyz = est_poses[valid_mask, :3, 3]
        ate_errors = np.linalg.norm(gt_xyz - est_xyz, axis=1)
        ate_rmse = float(np.sqrt(np.mean(ate_errors ** 2)))
        ate_med = float(np.median(ate_errors))
        print(f"  -> Trajectory Error vs GT: ATE RMSE = {ate_rmse*100:.2f} cm | Median = {ate_med*100:.2f} cm")

        ax.plot(gt_poses[:, 0, 3], gt_poses[:, 2, 3], "k--", lw=2, label="Ground Truth (Habitat)")
        ax.plot(est_xyz[:, 0], est_xyz[:, 2], "-", color="tab:orange", lw=1.8, label=f"RTAB-Map (ATE RMSE={ate_rmse*100:.1f} cm)")
        ax.plot(gt_poses[0, 0, 3], gt_poses[0, 2, 3], "go", ms=8, label="Start (Frame 0)")
        ax.set_title(f"{os.path.basename(sess_dir)}: RTAB-Map vs Ground Truth Trajectory")
    else:
        # Automatically level the real-world room & trajectory to the horizontal floor!
        est_poses = level_poses_to_floor(sess_dir, est_poses)
        est_xyz = est_poses[valid_mask, :3, 3]
        path_len = float(np.linalg.norm(np.diff(est_xyz, axis=0), axis=1).sum())
        loop_err = float(np.linalg.norm(est_xyz[-1, [0, 2]] - est_xyz[0, [0, 2]]))
        print(f"  -> Real-world trajectory length: {path_len:.2f} m | Start-to-End 2D gap: {loop_err*100:.1f} cm")
        ax.plot(est_xyz[:, 0], est_xyz[:, 2], "-", color="tab:orange", lw=2.0, label=f"RTAB-Map Trajectory ({path_len:.1f} m)")
        ax.plot(est_xyz[0, 0], est_xyz[0, 2], "go", ms=8, label="Start (Frame 0)")
        ax.plot(est_xyz[-1, 0], est_xyz[-1, 2], "rs", ms=8, label="End")
        ax.set_title(f"{os.path.basename(sess_dir)}: RealSense RGB-D RTAB-Map Trajectory")

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Z (m)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig_path = os.path.join(sess_dir, "rtabmap_traj.png")
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)
    print(f"  -> Saved trajectory plot: {fig_path}")

    out_npy = os.path.join(sess_dir, "rtabmap_poses.npy")
    np.save(out_npy, est_poses)
    print(f"  -> Saved poses: {out_npy}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+", help="Session folder paths, e.g. sessions/S1")
    ap.add_argument("--overwrite", action="store_true", help="Re-run RTAB-Map even if rtabmap.db exists")
    args = ap.parse_args()
    for sess in args.sessions:
        run_rtabmap_slam(sess, overwrite=args.overwrite)


if __name__ == "__main__":
    main()