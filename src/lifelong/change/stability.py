"""A small persistent Beta stability field over map voxels."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StabilityField:
    voxel_size: float = 0.05
    alpha0: float = 1.0
    beta0: float = 1.0
    _counts: dict[tuple[int, int, int], list[float]] = field(default_factory=dict)

    def update(self, points: np.ndarray, stable: bool, weight: float = 1.0) -> None:
        for key in np.unique(np.floor(np.asarray(points) / self.voxel_size).astype(np.int64), axis=0):
            k = tuple(int(v) for v in key)
            ab = self._counts.setdefault(k, [self.alpha0, self.beta0])
            ab[0 if stable else 1] += float(weight)

    def probability(self, points: np.ndarray) -> np.ndarray:
        out = []
        for key in np.floor(np.asarray(points) / self.voxel_size).astype(np.int64):
            a, b = self._counts.get(tuple(int(v) for v in key), [self.alpha0, self.beta0])
            out.append(a / (a + b))
        return np.asarray(out, dtype=np.float32)

    def save(self, path: str) -> None:
        keys = np.array(list(self._counts), dtype=np.int64).reshape(-1, 3)
        values = np.array(list(self._counts.values()), dtype=np.float32).reshape(-1, 2)
        np.savez_compressed(path, voxel_size=self.voxel_size, keys=keys, alpha_beta=values)

    @classmethod
    def load(cls, path: str) -> "StabilityField":
        z = np.load(path)
        obj = cls(float(z["voxel_size"]))
        obj._counts = {tuple(int(v) for v in k): [float(ab[0]), float(ab[1])]
                       for k, ab in zip(z["keys"], z["alpha_beta"])}
        return obj
