"""Apply a session's object changes to the base scene and return ground truth.

changes = {
  "remove": ["frl_apartment_chair_01"],                # substrings of rigid object handles
  "move": [{"object": "frl_apartment_chair_02",       # keep identity, change world position
            "position": [x, z], "yaw_deg": 30}],
  "add": [{"template": "frl_apartment_beanbag",         # substring of an object template
           "position": [x, z],                          # optional, world metres; random free spot if omitted
           "yaw_deg": 30}],                             # optional
}
A moved object keeps one object identity and records both its old and new bounding boxes.

Ground-truth entries are in the Habitat world frame (y up), shared by every session.
"""
from __future__ import annotations

import os

import numpy as np
import magnum as mn
from habitat_sim.physics import MotionType

from .habitat_env import world_aabb


def _entry(name: str, kind: str, lo: np.ndarray, hi: np.ndarray, template: str | None = None) -> dict:
    e = {"object": name, "type": kind, "bbox_min": lo.round(4).tolist(), "bbox_max": hi.round(4).tolist(),
         "center": ((lo + hi) / 2).round(4).tolist()}
    if template:
        e["template"] = template
    return e


def _find_object(rom, key: str):
    handles = rom.get_object_handles()
    hits = [h for h in handles if h == key] or [h for h in handles if key in h]
    if len(hits) != 1:
        raise ValueError(f"object '{key}' matched {len(hits)} objects: {hits[:10]}")
    return rom.get_object_by_handle(hits[0])


def _find_template(otm, key: str) -> str:
    cands = otm.get_template_handles(key)
    exact = [c for c in cands if os.path.basename(c).split(".")[0] == key]
    if len(exact) == 1:
        return exact[0]
    if len(cands) == 1:
        return cands[0]
    raise ValueError(f"Template '{key}' matched {len(cands)} templates: {cands[:10]}")


def _footprint_free(pf, lo, hi, y) -> bool:
    corners = [(lo[0], lo[2]), (lo[0], hi[2]), (hi[0], lo[2]), (hi[0], hi[2])]
    return all(pf.is_navigable(np.array([x, y, z], dtype=np.float32)) for x, z in corners)


def apply_changes(sim, changes: dict | None, seed: int) -> list[dict]:
    changes = changes or {}
    rom = sim.get_rigid_object_manager()
    otm = sim.get_object_template_manager()
    pf = sim.pathfinder
    rng = np.random.default_rng(seed + 1000)
    pf.seed(seed + 1000)
    gt: list[dict] = []

    for key in changes.get("remove") or []:
        obj = _find_object(rom, key)
        lo, hi = world_aabb(obj)
        gt.append(_entry(obj.handle, "removed", lo, hi))
        rom.remove_object_by_handle(obj.handle)

    # With furniture in the navmesh, flat tops of tall furniture are also "navigable". Added objects must
    # stand on the floor, so estimate the floor height (most navigable area is floor) and reject other levels.
    ys = np.array([pf.get_random_navigable_point()[1] for _ in range(500)], dtype=np.float64)
    ys = ys[np.isfinite(ys)]
    floor_level = float(np.median(ys))
    pf.seed(seed + 1000)  # restart the sequence so placements stay reproducible for a given seed

    placed: list[np.ndarray] = []

    for spec in changes.get("move") or []:
        obj = _find_object(rom, spec["object"])
        old_lo, old_hi = world_aabb(obj)
        old_center = (old_lo + old_hi) / 2
        min_move_distance = float(spec.get("min_distance_m", 0.0))

        if "position" in spec:
            x, z = spec["position"]
            p = np.asarray(pf.snap_point(np.array([x, floor_level, z], dtype=np.float32)), dtype=np.float64)
            if not np.all(np.isfinite(p)) or abs(p[1] - floor_level) > 0.15:
                raise ValueError(f"move position {spec['position']} is not on the floor navmesh")
            displacement = float(np.linalg.norm((p - old_center)[[0, 2]]))
            if displacement < min_move_distance:
                raise ValueError(f"move destination is only {displacement:.2f} m from {obj.handle}; "
                                 f"expected at least {min_move_distance:.2f} m")
        else:
            for _ in range(200):
                p = np.asarray(pf.get_random_navigable_point(), dtype=np.float64)
                if np.all(np.isfinite(p)) and abs(p[1] - floor_level) <= 0.15:
                    displacement = float(np.linalg.norm((p - old_center)[[0, 2]]))
                    if displacement >= min_move_distance:
                        break
            else:
                raise RuntimeError(f"No move destination at least {min_move_distance:.2f} m "
                                   f"from {obj.handle}")

        # Static rigid objects ignore transform updates in Habitat.
        # Temporarily switch to kinematic while applying the new transform.
        obj.motion_type = MotionType.KINEMATIC

        if "yaw_deg" in spec:
            obj.rotation = mn.Quaternion.rotation(mn.Rad(np.deg2rad(spec["yaw_deg"])), mn.Vector3.y_axis())
        obj.translation = mn.Vector3(p[0], p[1], p[2])
        new_lo, _ = world_aabb(obj)
        obj.translation = obj.translation + mn.Vector3(0.0, floor_level - new_lo[1] + 0.005, 0.0)
        new_lo, new_hi = world_aabb(obj)

        # Keep the moved object fixed for the recorded session.
        obj.motion_type = MotionType.STATIC

        e = _entry(obj.handle, "moved", old_lo, old_hi)
        e.update({"old_bbox_min": e.pop("bbox_min"), "old_bbox_max": e.pop("bbox_max"),
                  "old_center": e.pop("center"),
                  "new_bbox_min": new_lo.round(4).tolist(), "new_bbox_max": new_hi.round(4).tolist(),
                  "new_center": ((new_lo + new_hi) / 2).round(4).tolist(),
                  "translation_m": round(float(np.linalg.norm((new_lo + new_hi) / 2 - old_center)), 4)})
        e["bbox_min"] = np.minimum(old_lo, new_lo).round(4).tolist()
        e["bbox_max"] = np.maximum(old_hi, new_hi).round(4).tolist()
        gt.append(e)
        placed.append(p)
        print(f"[changes] moved {obj.handle} by {e['translation_m']:.2f} m to "
              f"x={p[0]:.2f} z={p[2]:.2f}")

    for spec in changes.get("add") or []:
        tmpl = _find_template(otm, spec["template"])
        obj = rom.add_object_by_template_handle(tmpl)
        if obj is None:
            raise RuntimeError(f"Could not add object from template {tmpl}")
        obj.motion_type = MotionType.KINEMATIC
        yaw = np.deg2rad(spec.get("yaw_deg", rng.uniform(0, 360)))
        obj.rotation = mn.Quaternion.rotation(mn.Rad(yaw), mn.Vector3.y_axis())

        for attempt in range(200):
            if "position" in spec:
                x, z = spec["position"]
                p = np.asarray(pf.snap_point(np.array([x, floor_level, z], dtype=np.float32)), dtype=np.float64)
                if not np.all(np.isfinite(p)) or abs(p[1] - floor_level) > 0.15:
                    raise ValueError(f"position {spec['position']} is not on the floor navmesh")
            else:
                p = np.asarray(pf.get_random_navigable_point(), dtype=np.float64)
                if not np.all(np.isfinite(p)) or abs(p[1] - floor_level) > 0.15:
                    continue  # on top of furniture, not the floor
                if any(np.linalg.norm((p - q)[[0, 2]]) < 1.0 for q in placed):
                    continue
            floor_y = p[1]
            obj.translation = mn.Vector3(p[0], floor_y, p[2])
            lo, hi = world_aabb(obj)
            obj.translation = obj.translation + mn.Vector3(0.0, floor_y - lo[1] + 0.005, 0.0)
            lo, hi = world_aabb(obj)
            if "position" in spec or _footprint_free(pf, lo, hi, floor_y):
                break
        else:
            raise RuntimeError(f"No free spot found for {spec['template']}")

        obj.motion_type = MotionType.STATIC
        placed.append(p)
        print(f"[changes] added {os.path.basename(tmpl).split('.')[0]} at x={p[0]:.2f} z={p[2]:.2f}, "
              f"bottom y={lo[1]:.2f} (floor {floor_level:.2f})")
        gt.append(_entry(obj.handle, "added", lo, hi, template=os.path.basename(tmpl)))

    return gt
