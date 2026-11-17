"""Learned components: SALAD global descriptors and SuperPoint + LightGlue local matching.

Both run on CPU (no CUDA on the team laptops); pass device="cuda" where a GPU exists.
Weights download automatically on first use (SALAD and SuperPoint/LightGlue from GitHub releases,
the DINOv2 backbone from Meta), then are cached by torch.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> 3xHxW float in [0, 1]."""
    # PIL-backed arrays can be C-contiguous but read-only.  Torch warns that a
    # tensor sharing such storage would have undefined behaviour if modified.
    return torch.from_numpy(np.array(rgb, copy=True, order="C")).permute(2, 0, 1).float() / 255.0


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
    """SuperPoint keypoints + LightGlue matcher."""

    def __init__(self, device: str = "cpu", max_kpts: int = 1024):
        from lightglue import LightGlue, SuperPoint
        self.device = device
        self.extractor = SuperPoint(max_num_keypoints=max_kpts).eval().to(device)
        self.matcher = LightGlue(features="superpoint").eval().to(device)

    @torch.no_grad()
    def extract(self, rgb: np.ndarray) -> dict:
        f = self.extractor.extract(to_tensor(rgb).to(self.device), resize=None)
        return {k: v[0].cpu() for k, v in f.items()}  # drop batch dim, keep on CPU for caching

    @torch.no_grad()
    def match(self, f0: dict, f1: dict) -> np.ndarray:
        """(K, 2) index pairs: column 0 into f0's keypoints, column 1 into f1's."""
        b0 = {k: v[None].to(self.device) for k, v in f0.items()}
        b1 = {k: v[None].to(self.device) for k, v in f1.items()}
        out = self.matcher({"image0": b0, "image1": b1})
        return out["matches"][0].cpu().numpy()
