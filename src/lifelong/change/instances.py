"""Instance-ID labelling and moved-object association for Habitat change clusters.

This module is optional: legacy sessions without ``instance/`` and ``instance_map.json``
continue through the geometric change detector unchanged.
"""
from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
from PIL import Image


def load_instance_map(session: str) -> dict[int, dict]:
    path = os.path.join(session, "instance_map.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return {int(k): v for k, v in json.load(f).items()}


def dominant_instance(votes: list[int] | np.ndarray, mapping: dict[int, dict]) -> dict:
    """Return the dominant known rigid-object ID and a vote confidence."""
    known = [int(v) for v in votes if int(v) in mapping]
    if not known:
        return {"instance_id": None, "instance_object": None, "instance_confidence": 0.0,
                "instance_votes": 0}
    counts = Counter(known)
    instance_id, count = counts.most_common(1)[0]
    return {"instance_id": instance_id, "instance_object": mapping[instance_id]["object"],
            "instance_confidence": count / len(known), "instance_votes": len(known)}


def label_points(points: np.ndarray, session: str, every: int = 2, depth_tolerance: float = 0.05,
                 pose_transform: np.ndarray | None = None) -> dict:
    """Label world points by multi-view voting in recorded Habitat instance images.

    Depth agreement prevents a cluster behind an object from borrowing the foreground object's ID.
    ``pose_transform`` maps the session world frame into the reference world frame.
    """
    mapping = load_instance_map(session)
    instance_dir = os.path.join(session, "instance")
    if not mapping or not os.path.isdir(instance_dir) or len(points) == 0:
        return dominant_instance([], mapping)
    with open(os.path.join(session, "intrinsics.json")) as f:
        K = json.load(f)
    poses = np.load(os.path.join(session, "poses.npy"))
    if pose_transform is not None:
        poses = np.einsum("ij,njk->nik", pose_transform, poses)
    votes: list[int] = []
    # Sample a bounded number of cluster points so object labelling remains cheap.
    step = max(1, len(points) // 2000)
    pts = np.asarray(points[::step], dtype=np.float64)
    for i in range(0, len(poses), every):
        ipath = os.path.join(instance_dir, f"{i:06d}.png")
        dpath = os.path.join(session, "depth", f"{i:06d}.png")
        if not os.path.exists(ipath):
            continue
        inst = np.asarray(Image.open(ipath), dtype=np.int64)
        depth = np.asarray(Image.open(dpath), dtype=np.float32) / 1000.0
        T = poses[i]
        pc = (pts - T[:3, 3]) @ T[:3, :3]
        z = pc[:, 2]
        valid = z > 0.1
        idx = np.nonzero(valid)[0]
        u = np.rint(pc[idx, 0] / z[idx] * K["fx"] + K["cx"]).astype(int)
        v = np.rint(pc[idx, 1] / z[idx] * K["fy"] + K["cy"]).astype(int)
        inside = (u >= 0) & (u < inst.shape[1]) & (v >= 0) & (v < inst.shape[0])
        idx, u, v = idx[inside], u[inside], v[inside]
        agrees = np.abs(depth[v, u] - z[idx]) <= depth_tolerance
        votes.extend(inst[v[agrees], u[agrees]].tolist())
    return dominant_instance(votes, mapping)


def associate_moved(clusters: list[dict], moved_candidates: list[str] | set[str] | None = None,
                    min_displacement_m: float = 0.35) -> list[dict]:
    """Pair removed+added clusters only when identity and motion evidence agree.

    ``moved_candidates`` is the scene-graph outlier set when available. The
    displacement check is retained as a second guard against false associations
    caused by small visibility/segmentation differences on static objects.
    """
    removed: dict[str, list[dict]] = {}
    added: dict[str, list[dict]] = {}
    allowed = None if moved_candidates is None else set(moved_candidates)
    for c in clusters:
        obj = c.get("instance_object")
        groups = removed if c.get("type") == "removed" else added if c.get("type") == "added" else None
        if obj and groups is not None:
            groups.setdefault(obj, []).append(c)

    pairs = {}
    for obj in sorted(set(removed) & set(added)):
        if allowed is not None and obj not in allowed:
            continue
        old = max(removed[obj], key=lambda c: c["num_points"])
        new = max(added[obj], key=lambda c: c["num_points"])
        old_center = np.asarray(old["centroid"], dtype=np.float64)
        new_center = np.asarray(new["centroid"], dtype=np.float64)
        displacement = float(np.linalg.norm(new_center - old_center))
        if not np.isfinite(displacement) or displacement < min_displacement_m:
            continue
        pairs[obj] = (old, new, displacement)

    consumed = {id(c) for old, new, _ in pairs.values() for c in (old, new)}
    out = [c for c in clusters if id(c) not in consumed]
    for obj, (old, new, displacement) in pairs.items():
        out.append({
            "type": "moved", "instance_object": obj,
            "instance_id": new.get("instance_id"),
            "instance_confidence": min(old.get("instance_confidence", 0.0),
                                       new.get("instance_confidence", 0.0)),
            "old_centroid": old["centroid"], "new_centroid": new["centroid"],
            "old_bbox_min": old["bbox_min"], "old_bbox_max": old["bbox_max"],
            "new_bbox_min": new["bbox_min"], "new_bbox_max": new["bbox_max"],
            "num_points": old["num_points"] + new["num_points"],
            "largest_side": max(old["largest_side"], new["largest_side"]),
            "displacement_m": round(displacement, 4),
            "components": {"removed": old, "added": new},
        })
    return out
