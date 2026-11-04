"""Record a real-world RGB-D session from an Intel RealSense D455 directly into our session format.

Usage:
  uv pip install pyrealsense2
  python scripts/record_realsense.py sessions/real_S1 --fps 6

Controls in the live OpenCV window:
  SPACE : Start / Pause recording
  q / ESC: Stop and save session
"""
from __future__ import annotations

import argparse
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
import pyrealsense2 as rs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir", help="Output session directory, e.g. sessions/real_S1")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps", type=float, default=6.0, help="Target recording frame rate (Hz)")
    ap.add_argument("--max-frames", type=int, default=1000)
    args = ap.parse_args()

    rgb_dir = os.path.join(args.out_dir, "rgb")
    depth_dir = os.path.join(args.out_dir, "depth")
    os.makedirs(rgb_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)

    # Configure RealSense pipeline (30 Hz sensor stream, hardware-aligned Depth-to-Color)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, args.width, args.height, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, 30)

    profile = pipeline.start(config)
    align = rs.align(rs.stream.color)

    # Read factory depth scale (typically 0.001 m = 1 mm) and color camera intrinsics
    depth_sensor = profile.get_device().first_depth_sensor()
    depth_scale_m = depth_sensor.get_depth_scale()  # metres per z16 unit

    color_stream = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = color_stream.get_intrinsics()
    K = {
        "width": int(intr.width),
        "height": int(intr.height),
        "fx": float(intr.fx),
        "fy": float(intr.fy),
        "cx": float(intr.ppx),
        "cy": float(intr.ppy),
    }
    with open(os.path.join(args.out_dir, "intrinsics.json"), "w") as f:
        json.dump(K, f, indent=2)
    with open(os.path.join(args.out_dir, "gt_changes.json"), "w") as f:
        json.dump([], f)

    print(f"RealSense initialized! Intrinsics: {K}, depth_scale={depth_scale_m}m")
    print(">>> Press SPACE in the preview window to START recording, and 'q' to finish. <<<")

    recording = False
    frame_idx = 0
    last_save_t = 0.0
    min_dt = 1.0 / args.fps

    try:
        while frame_idx < args.max_frames:
            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)
            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()
            if not color_frame or not depth_frame:
                continue

            rgb = np.asanyarray(color_frame.get_data())  # (H, W, 3) uint8 RGB
            raw_depth = np.asanyarray(depth_frame.get_data())  # (H, W) uint16

            # Convert depth to exact millimetres (uint16) to match our session contract
            depth_mm = np.clip(np.round(raw_depth.astype(np.float32) * (depth_scale_m * 1000.0)), 0, 65535).astype(np.uint16)

            now = time.time()
            if recording and (now - last_save_t >= min_dt):
                Image.fromarray(rgb).save(os.path.join(rgb_dir, f"{frame_idx:06d}.png"))
                Image.fromarray(depth_mm).save(os.path.join(depth_dir, f"{frame_idx:06d}.png"))
                frame_idx += 1
                last_save_t = now

            # Build live visualization (BGR + Colorized Depth side-by-side)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_mm, alpha=255.0 / 4000.0), cv2.COLORMAP_JET)
            status = f"REC [{frame_idx}/{args.max_frames}]" if recording else "PAUSED (Press SPACE to record)"
            color_txt = (0, 0, 255) if recording else (0, 255, 0)
            cv2.putText(bgr, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color_txt, 2)
            cv2.imshow("RealSense D455 (Left: RGB, Right: Depth)", np.hstack([bgr, depth_vis]))

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                recording = not recording
                print("Recording:", recording)
            elif key in (ord("q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(
            {
                "session": os.path.basename(args.out_dir),
                "sensor": "RealSense D455",
                "num_frames": frame_idx,
                "fps": args.fps,
                "camera": K,
            },
            f,
            indent=2,
        )
    print(f"Saved {frame_idx} frames to {args.out_dir}!")


if __name__ == "__main__":
    main()