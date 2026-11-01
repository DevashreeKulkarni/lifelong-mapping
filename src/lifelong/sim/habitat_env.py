"""Shared Habitat setup for component A.

Every script that creates a simulator should go through make_sim(), so the
non-NVIDIA fix (gpu_device_id = -1) and the camera spec live in one place.
"""
from __future__ import annotations

import numpy as np
import yaml
import magnum as mn
import habitat_sim
from habitat_sim.physics import MotionType


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def intrinsics(cfg: dict) -> dict:
    cam = cfg["camera"]
    w, h = cam["width"], cam["height"]
    fx = (w / 2.0) / np.tan(np.deg2rad(cam["hfov_deg"]) / 2.0)
    return {"width": w, "height": h, "fx": fx, "fy": fx, "cx": w / 2.0, "cy": h / 2.0}


def make_sim(cfg: dict) -> habitat_sim.Simulator:
    backend = habitat_sim.SimulatorConfiguration()
    backend.scene_dataset_config_file = cfg["scene_dataset"]
    backend.scene_id = cfg["scene"]
    backend.enable_physics = habitat_sim.built_with_bullet
    backend.gpu_device_id = int(cfg.get("gpu_device_id", -1))

    cam = cfg["camera"]
    specs = []
    for uuid, stype in (("color", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)):
        s = habitat_sim.CameraSensorSpec()
        s.uuid = uuid
        s.sensor_type = stype
        s.resolution = [cam["height"], cam["width"]]
        s.position = [0.0, cam["cam_height_m"], 0.0]
        s.orientation = [np.deg2rad(cam.get("pitch_deg", 0.0)), 0.0, 0.0]  # radians; negative pitch looks down
        s.hfov = mn.Deg(cam["hfov_deg"])
        specs.append(s)

    agent_cfg = habitat_sim.agent.AgentConfiguration(sensor_specifications=specs)
    return habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent_cfg]))


def set_all_static(sim: habitat_sim.Simulator) -> None:
    """Freeze the scene's rigid objects so nothing moves and the navmesh can include them."""
    rom = sim.get_rigid_object_manager()
    for h in rom.get_object_handles():
        rom.get_object_by_handle(h).motion_type = MotionType.STATIC


def recompute_navmesh(sim: habitat_sim.Simulator, cfg: dict) -> None:
    ns = habitat_sim.NavMeshSettings()
    ns.set_defaults()
    ns.agent_radius = cfg["navmesh"]["agent_radius"]
    ns.agent_height = cfg["navmesh"]["agent_height"]
    ns.include_static_objects = True
    ok = sim.recompute_navmesh(sim.pathfinder, ns)
    if not ok or not sim.pathfinder.is_loaded:
        raise RuntimeError("Navmesh recompute failed")


def world_aabb(obj) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned world bounding box (min, max) of a rigid object, in metres."""
    try:
        bb = obj.root_scene_node.cumulative_bb
    except AttributeError:
        bb = obj.collision_shape_aabb
    lo, hi = bb.min, bb.max
    T = obj.transformation
    pts = np.array([
        list(T.transform_point(mn.Vector3(x, y, z)))
        for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)
    ])
    return pts.min(axis=0), pts.max(axis=0)


def scene_objects(sim: habitat_sim.Simulator) -> list[dict]:
    rom = sim.get_rigid_object_manager()
    out = []
    for h in rom.get_object_handles():
        lo, hi = world_aabb(rom.get_object_by_handle(h))
        out.append({"handle": h, "center": ((lo + hi) / 2).tolist(), "size": (hi - lo).tolist(),
                    "bbox_min": lo.tolist(), "bbox_max": hi.tolist()})
    out.sort(key=lambda o: -np.prod(o["size"]))
    return out


def object_templates(sim: habitat_sim.Simulator) -> list[str]:
    return sorted(sim.get_object_template_manager().get_template_handles(""))
