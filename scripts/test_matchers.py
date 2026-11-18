"""Sanity check for every feature/matcher configuration (about 1 minute; downloads weights on first run).

  python scripts/test_matchers.py                     # uses sessions/S1/rgb/000000.png
  python scripts/test_matchers.py --image path.png

Warps one image by a known homography (rotation, zoom, perspective), extracts and matches features with each
configuration, and counts a match as correct if it lands within 3 px of where the homography says it should.
A working configuration gives hundreds of matches with a high correct rate.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from lifelong.localisation.models import Matcher  # noqa: E402

CONFIGS = [("superpoint", "lightglue"), ("superpoint", "nn"), ("aliked", "lightglue"), ("disk", "lightglue"),
           ("sift", "lightglue"), ("sift", "nn"), ("orb", "nn")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="sessions/S1/rgb/000000.png")
    a = ap.parse_args()
    img = np.asarray(Image.open(a.image).convert("RGB"))
    h, w = img.shape[:2]
    c = np.array([w / 2, h / 2])
    ang = np.deg2rad(15)
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * 1.1
    H = np.eye(3)
    H[:2, :2] = R
    H[:2, 2] = c - R @ c + [10, -8]
    H[2, :2] = [2e-4, -1e-4]
    warped = cv2.warpPerspective(img, H, (w, h))

    print(f"{'config':<22} {'kpts':>6} {'matches':>8} {'correct %':>10} {'time (s)':>9}")
    for feat, mat in CONFIGS:
        name = f"{feat}+{mat}"
        try:
            m = Matcher("cpu", 1024, feat, mat)
            t0 = time.time()
            f0, f1 = m.extract(img), m.extract(warped)
            pairs = m.match(f0, f1)
            dt = time.time() - t0
            if len(pairs) == 0:
                print(f"{name:<22} {len(f0['keypoints']):>6} {0:>8} {'-':>10} {dt:>9.2f}")
                continue
            p0 = f0["keypoints"].numpy()[pairs[:, 0]]
            p1 = f1["keypoints"].numpy()[pairs[:, 1]]
            proj = cv2.perspectiveTransform(p0[None].astype(np.float64), H)[0]
            ok = np.linalg.norm(proj - p1, axis=1) < 3.0
            print(f"{name:<22} {len(f0['keypoints']):>6} {len(pairs):>8} {100 * ok.mean():>9.1f}% {dt:>9.2f}")
        except Exception as e:  # report and carry on with the other configurations
            print(f"{name:<22} FAILED: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
