"""Conservative object-level verification using scene-graph consistency.

This is a post-detection verification stage for sessions with reliable instance IDs.
Raw geometric detections are retained by the caller for audit; the function
returns only candidates that are not contradicted by the scene graph or by the
configured movable-object shape bounds.
"""
from __future__ import annotations

from collections import Counter


def filter_graph_consistent_detections(
    clusters: list[dict],
    stable_objects: list[str] | set[str],
    floor_y: float,
    cfg: dict,
) -> tuple[list[dict], dict]:
    """Remove detections contradicted by stable graph inliers or implausible unlabelled shapes.

    A labelled added/removed cluster whose identity is a scene-graph inlier is
    inconsistent with the object-level alignment and is suppressed. Moved
    detections are never removed by this rule.

    Unlabelled added/removed clusters are retained only if their grown geometry
    falls within the configured movable-object height/vertical-extent bounds.
    This is intentionally limited to unlabelled detections; labelled objects
    are validated using graph identity instead.
    """
    stable = set(stable_objects or [])
    kept: list[dict] = []
    suppressed = Counter()

    for cluster in clusters:
        kind = cluster.get("type")
        if kind not in {"added", "removed"}:
            kept.append(cluster)
            continue

        identity = cluster.get("instance_object")
        if identity and identity in stable:
            suppressed["stable_graph_identity"] += 1
            continue

        if not identity and cfg.get("filter_unlabelled_by_shape", True):
            centroid = cluster.get("centroid")
            bbox_min = cluster.get("bbox_min")
            bbox_max = cluster.get("bbox_max")
            if centroid is not None and bbox_min is not None and bbox_max is not None:
                centre_height = float(centroid[1]) - float(floor_y)
                vertical_extent = float(bbox_max[1]) - float(bbox_min[1])
                if centre_height < float(cfg.get("min_centre_height", 0.10)):
                    suppressed["unlabelled_below_min_height"] += 1
                    continue
                if centre_height > float(cfg.get("max_centre_height", 1.80)):
                    suppressed["unlabelled_above_max_height"] += 1
                    continue
                if vertical_extent < float(cfg.get("min_vertical_extent", 0.10)):
                    suppressed["unlabelled_too_thin"] += 1
                    continue
                if vertical_extent > float(cfg.get("max_vertical_extent", 1.90)):
                    suppressed["unlabelled_too_tall"] += 1
                    continue

        kept.append(cluster)

    return kept, {
        "input_detections": len(clusters),
        "verified_detections": len(kept),
        "suppressed_detections": len(clusters) - len(kept),
        "suppressed_by_reason": dict(suppressed),
        "stable_graph_objects": len(stable),
        "policy": "suppress labelled stable-graph inliers; shape-gate unlabelled added/removed candidates",
    }


def filter_changed_points_by_verified_detections(
    changed: tuple,
    verified_detections: list[dict],
    margin_m: float = 0.05,
) -> tuple[tuple, dict]:
    """Restrict persistent-map updates to geometry belonging to verified detections.

    ``changed`` is ``(removed_reference_points, added_aligned_query_points)``.
    Added query points are already expressed in the reference coordinate frame
    by the joint pipeline's query transform. For MOVED detections, the removed
    and added component boxes are handled separately.

    This function deliberately fails closed: points are not used for a map
    update unless they fall inside a verified detection's corresponding box.
    """
    import numpy as np

    removed_points = np.asarray(changed[0], dtype=np.float64).reshape(-1, 3)
    added_points = np.asarray(changed[1], dtype=np.float64).reshape(-1, 3)
    removed_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    added_boxes: list[tuple[np.ndarray, np.ndarray]] = []
    missing_boxes = 0

    def add_box(target, candidate):
        nonlocal missing_boxes
        if not isinstance(candidate, dict):
            missing_boxes += 1
            return
        lo = candidate.get("bbox_min")
        hi = candidate.get("bbox_max")
        if lo is None or hi is None:
            missing_boxes += 1
            return
        lo = np.asarray(lo, dtype=np.float64).reshape(-1)
        hi = np.asarray(hi, dtype=np.float64).reshape(-1)
        if (lo.size != 3 or hi.size != 3 or not np.all(np.isfinite(lo))
                or not np.all(np.isfinite(hi)) or np.any(hi < lo)):
            missing_boxes += 1
            return
        target.append((lo, hi))

    for detection in verified_detections:
        kind = detection.get("type")
        if kind == "removed":
            add_box(removed_boxes, detection)
        elif kind == "added":
            add_box(added_boxes, detection)
        elif kind == "moved":
            components = detection.get("components") or {}
            add_box(removed_boxes, components.get("removed"))
            add_box(added_boxes, components.get("added"))

    def inside_any(points, boxes):
        if not len(points) or not boxes:
            return np.zeros(len(points), dtype=bool)
        mask = np.zeros(len(points), dtype=bool)
        margin = max(0.0, float(margin_m))
        for lo, hi in boxes:
            mask |= np.all((points >= lo - margin) & (points <= hi + margin), axis=1)
        return mask

    removed_mask = inside_any(removed_points, removed_boxes)
    added_mask = inside_any(added_points, added_boxes)
    filtered = (removed_points[removed_mask], added_points[added_mask])
    info = {
        "removed_points_input": int(len(removed_points)),
        "removed_points_kept": int(removed_mask.sum()),
        "removed_points_excluded": int(len(removed_points) - removed_mask.sum()),
        "added_points_input": int(len(added_points)),
        "added_points_kept": int(added_mask.sum()),
        "added_points_excluded": int(len(added_points) - added_mask.sum()),
        "verified_detection_boxes_removed": len(removed_boxes),
        "verified_detection_boxes_added": len(added_boxes),
        "missing_or_invalid_boxes": int(missing_boxes),
        "margin_m": float(max(0.0, margin_m)),
        "policy": "persistent map updates restricted to verified detection component AABBs",
    }
    return filtered, info
