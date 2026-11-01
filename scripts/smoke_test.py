"""Smoke test: render one RGB + depth frame in Habitat with the project's agent spec.

Run from the repo root after downloading habitat_test_scenes into data/.
Outputs: smoke_rgb.png, smoke_depth_mm.png (16-bit, millimetres)
"""
import os
import numpy as np
from PIL import Image
import magnum as mn
import habitat_sim

SCENE = "data/scene_datasets/habitat-test-scenes/apartment_1.glb"
W, H, HFOV, CAM_HEIGHT = 640, 480, 90.0, 1.2

print("habitat-sim version:", habitat_sim.__version__)
print("built with bullet  :", habitat_sim.built_with_bullet)
assert os.path.exists(SCENE), f"Scene not found: {SCENE} (run from the repo root after downloading data)"

backend = habitat_sim.SimulatorConfiguration()
backend.scene_id = SCENE
backend.enable_physics = habitat_sim.built_with_bullet
backend.gpu_device_id = -1   # no CUDA: let Magnum pick the EGL device (AMD)

def make_spec(uuid, stype):
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = uuid
    spec.sensor_type = stype
    spec.resolution = [H, W]
    spec.position = [0.0, CAM_HEIGHT, 0.0]
    spec.hfov = mn.Deg(HFOV)
    return spec

agent_cfg = habitat_sim.agent.AgentConfiguration(
    sensor_specifications=[
        make_spec("color", habitat_sim.SensorType.COLOR),
        make_spec("depth", habitat_sim.SensorType.DEPTH),
    ]
)
sim = habitat_sim.Simulator(habitat_sim.Configuration(backend, [agent_cfg]))

pf = sim.pathfinder
print("navmesh loaded     :", pf.is_loaded)
pf.seed(0)
pos = pf.get_random_navigable_point() if pf.is_loaded else np.array([0.0, 0.0, 0.0])
state = habitat_sim.AgentState()
state.position = pos
sim.get_agent(0).set_state(state)
print("agent position     :", np.round(pos, 3))

obs = sim.get_sensor_observations()
rgb = obs["color"][..., :3]
depth_m = obs["depth"]

Image.fromarray(rgb).save("smoke_rgb.png")
depth_mm = np.clip(depth_m * 1000.0, 0, 65535).astype(np.uint16)
Image.fromarray(depth_mm).save("smoke_depth_mm.png")

valid = depth_m[depth_m > 0]
print("rgb shape          :", rgb.shape, rgb.dtype)
print("depth shape        :", depth_m.shape, depth_m.dtype)
print(f"depth (m) min/med/max: {valid.min():.3f} / {np.median(valid):.3f} / {valid.max():.3f}"
      if valid.size else "depth: NO VALID PIXELS (camera may be inside a wall)")
print("saved smoke_rgb.png and smoke_depth_mm.png")

fx = (W / 2.0) / np.tan(np.deg2rad(HFOV) / 2.0)
print(f"intrinsics         : fx=fy={fx:.2f}, cx={W/2}, cy={H/2}")
sim.close()
