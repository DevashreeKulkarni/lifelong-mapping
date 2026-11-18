"""Learned components: SALAD global descriptors and local features + matching.

Both run on CPU (no CUDA on the team laptops); pass device="cuda" where a GPU exists.
Weights download automatically on first use and are cached by torch.

Local features (Matcher):
  features: superpoint | aliked | disk | sift      (LightGlue extractors)
            orb                                    (OpenCV ORB, binary descriptors)
  matcher:  lightglue   learned matcher trained for that feature type (not available for ORB)
            nn          classic matching: nearest neighbour + Lowe ratio test + mutual check
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

FEATURES = ("superpoint", "aliked", "disk", "sift", "orb")
MATCHERS = ("lightglue", "nn")


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> 3xHxW float in [0, 1]."""
    return torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float() / 255.0


class Salad:
    """SALAD (DINOv2 ViT-B/14 + optimal-transport aggregation) global place descriptor."""

    def __init__(self, device: str = "cpu", size: int = 322):
        self.device = device
        self.size = size  # must be a multiple of 14
        self.model = torch.hub.load("serizba/salad", "dinov2_salad", trust_repo=True).eval().to(device)

    @torch.no_grad()
    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        x = to_tensor(rgb)[None]
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        x = ((x - _MEAN) / _STD).to(self.device)
        d = self.model(x)[0]
        return F.normalize(d, dim=0).cpu().numpy().astype(np.float32)


class Matcher:
    """Keypoint extraction + matching with a choice of feature type and matcher.

    extract() returns a dict with at least "keypoints" (torch float tensor, N x 2, pixel coordinates);
    match(f0, f1) returns (K, 2) index pairs: column 0 into f0's keypoints, column 1 into f1's.
    """

    def __init__(self, device: str = "cpu", max_kpts: int = 1024, features: str = "superpoint",
                 matcher: str = "lightglue", ratio: float = 0.8):
        if features not in FEATURES:
            raise ValueError(f"features must be one of {FEATURES}")
        if matcher not in MATCHERS:
            raise ValueError(f"matcher must be one of {MATCHERS}")
        if features == "orb" and matcher == "lightglue":
            raise ValueError("LightGlue has no ORB model; use --matcher nn with ORB")
        self.device, self.features, self.matcher_name, self.ratio = device, features, matcher, ratio

        if features == "orb":
            self.orb = cv2.ORB_create(nfeatures=max_kpts)
        else:
            import lightglue as lg
            cls = {"superpoint": lg.SuperPoint, "aliked": lg.ALIKED, "disk": lg.DISK, "sift": lg.SIFT}[features]
            kw = {"max_num_keypoints": max_kpts}
            if features == "sift":
                kw["backend"] = "opencv"
            self.extractor = cls(**kw).eval().to(device)
        if matcher == "lightglue":
            from lightglue import LightGlue
            self.lg = LightGlue(features=features).eval().to(device)

    # ------------------------------------------------------------------ extraction
    @torch.no_grad()
    def extract(self, rgb: np.ndarray) -> dict:
        if self.features == "orb":
            gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
            kps, desc = self.orb.detectAndCompute(gray, None)
            if desc is None or len(kps) == 0:
                return {"keypoints": torch.zeros((0, 2)), "descriptors": np.zeros((0, 32), np.uint8)}
            pts = torch.tensor(np.array([k.pt for k in kps], dtype=np.float32))
            return {"keypoints": pts, "descriptors": desc}
        f = self.extractor.extract(to_tensor(rgb).to(self.device), resize=None)
        return {k: v[0].cpu() for k, v in f.items() if torch.is_tensor(v)}  # drop batch dim, keep on CPU

    # ------------------------------------------------------------------ matching
    @torch.no_grad()
    def match(self, f0: dict, f1: dict) -> np.ndarray:
        if len(f0["keypoints"]) == 0 or len(f1["keypoints"]) == 0:
            return np.zeros((0, 2), np.int64)
        if self.matcher_name == "lightglue":
            b0 = {k: v[None].to(self.device) for k, v in f0.items() if torch.is_tensor(v)}
            b1 = {k: v[None].to(self.device) for k, v in f1.items() if torch.is_tensor(v)}
            out = self.lg({"image0": b0, "image1": b1})
            return out["matches"][0].cpu().numpy()
        return self._nn(f0["descriptors"], f1["descriptors"])

    def _nn(self, d0, d1) -> np.ndarray:
        """Nearest neighbour with Lowe's ratio test, kept only if the match is mutual."""
        if isinstance(d0, torch.Tensor):
            d0, d1 = d0.numpy().astype(np.float32), d1.numpy().astype(np.float32)
            norm = cv2.NORM_L2
        else:
            norm = cv2.NORM_HAMMING
        if len(d0) < 2 or len(d1) < 2:
            return np.zeros((0, 2), np.int64)
        bf = cv2.BFMatcher(norm)
        fwd = bf.knnMatch(d0, d1, k=2)
        bwd = {m.queryIdx: m.trainIdx for m in bf.match(d1, d0)}  # best match from 1 -> 0
        out = [(m.queryIdx, m.trainIdx) for m, n in (p for p in fwd if len(p) == 2)
               if m.distance < self.ratio * n.distance and bwd.get(m.trainIdx) == m.queryIdx]
        return np.array(out, dtype=np.int64).reshape(-1, 2)
