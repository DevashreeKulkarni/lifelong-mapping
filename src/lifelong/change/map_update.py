"""Conservative stability-gated updates for a persistent surface-point map."""
from __future__ import annotations

import numpy as np

from .stability import StabilityField


def selective_surface_update(reference_points: np.ndarray, added_points: np.ndarray,
                             removed_points: np.ndarray, stability: StabilityField,
                             max_stability_to_change: float = 0.45) -> tuple[np.ndarray, dict]:
    """Apply only changed voxels whose stability is low enough.

    This creates a separately saved candidate map; it never overwrites the reference TSDF.
    """
    reference_points = np.asarray(reference_points, dtype=np.float32)
    added_points = np.asarray(added_points, dtype=np.float32).reshape(-1, 3)
    removed_points = np.asarray(removed_points, dtype=np.float32).reshape(-1, 3)
    voxel = stability.voxel_size
    approved_removed = removed_points[stability.probability(removed_points) <= max_stability_to_change]
    remove_keys = {tuple(v) for v in np.floor(approved_removed / voxel).astype(np.int64)}
    ref_keys = np.floor(reference_points / voxel).astype(np.int64)
    keep = np.array([tuple(v) not in remove_keys for v in ref_keys], dtype=bool)
    approved_added = added_points[stability.probability(added_points) <= max_stability_to_change]
    if len(approved_added):
        _, unique = np.unique(np.floor(approved_added / voxel).astype(np.int64), axis=0, return_index=True)
        approved_added = approved_added[np.sort(unique)]
    updated = np.concatenate([reference_points[keep], approved_added], axis=0)
    return updated, {"reference_points": len(reference_points), "removed_points_applied": int((~keep).sum()),
                     "added_points_applied": len(approved_added), "updated_points": len(updated),
                     "max_stability_to_change": max_stability_to_change}
