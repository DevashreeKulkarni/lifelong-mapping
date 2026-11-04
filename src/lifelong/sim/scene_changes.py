"""Apply a session's object changes to the base scene and return ground truth.

changes = {
  "remove": ["frl_apartment_chair_01"],                # substrings of rigid object handles
  "add": [{"template": "frl_apartment_beanbag",         # substring of an object template
           "position": [x, z],                          # optional, world metres; random free spot if omitted
           "yaw_deg": 30}],                             # optional
}
A moved object is a remove plus an add.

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
        handles = rom.get_object_handles()
        hits = [h for h in handles if h == key] or [h for h in handles if key in h]
        if len(hits) != 1:
            raise ValueError(f"remove '{key}' matched {len(hits)} objects: {hits[:10]}")
        lo, hi = world_aabb(rom.get_object_by_handle(hits[0]))
        gt.append(_entry(hits[0], "removed", lo, hi))
        rom.remove_object_by_handle(hits[0])

    # With furniture in the navmesh, flat tops of tall furniture are also "navigable". Added objects must
    # stand on the floor, so estimate the floor height (most navigable area is floor) and reject other levels.
    ys = np.array([pf.get_random_navigable_point()[1] for _ in range(500)], dtype=np.float64)
    ys = ys[np.isfinite(ys)]
    floor_level = float(np.median(ys))
    pf.seed(seed + 1000)  # restart the sequence so placements stay reproducible for a given seed

    placed: list[np.ndarray] = []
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
