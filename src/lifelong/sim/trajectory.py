"""Waypoint trajectory generator.

1. Sample many navigable points on the largest navmesh island.
2. Pick num_waypoints spread out by farthest-point sampling (seeded, so each session differs).
3. Visit them in greedy nearest-neighbour order along navmesh shortest paths.
4. Walk at step_m spacing, never turning more than max_yaw_step_deg per frame,
   and do a 360 degree look-around at every waypoint (including the start).

Returns a list of (position[3], yaw_rad) agent poses. Yaw 0 faces -z (Habitat forward).
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import habitat_sim


def _wrap(a: float) -> float:
    return (a + np.pi) % (2 * np.pi) - np.pi


def yaw_towards(d: np.ndarray) -> float:
    """Yaw about +y that makes the agent's forward (-z) point along d (x, z used)."""
    return float(np.arctan2(-d[0], -d[2]))


def _sample_points(pf, n: int) -> np.ndarray:
    pts = []
    for _ in range(n):
        p = np.asarray(pf.get_random_navigable_point(), dtype=np.float64)
        if np.all(np.isfinite(p)):
            pts.append(p)
    pts = np.array(pts)
    try:  # keep the largest island so every waypoint is reachable
        isl = np.array([pf.get_island(p) for p in pts])
        main = Counter(isl.tolist()).most_common(1)[0][0]
        pts = pts[isl == main]
    except AttributeError:
        pass
    return pts


def _farthest_point_sampling(pts: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    xz = pts[:, [0, 2]]
    idx = [int(rng.integers(len(pts)))]
    d = np.linalg.norm(xz - xz[idx[0]], axis=1)
    for _ in range(k - 1):
        idx.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(xz - xz[idx[-1]], axis=1))
    return pts[idx]


def _greedy_order(wps: np.ndarray) -> np.ndarray:
    order, left = [0], list(range(1, len(wps)))
    while left:
        last = wps[order[-1]]
        j = min(left, key=lambda i: np.linalg.norm((wps[i] - last)[[0, 2]]))
        order.append(j)
        left.remove(j)
    return wps[order]


def _shortest_path(pf, a, b):
    sp = habitat_sim.ShortestPath()
    sp.requested_start = a
    sp.requested_end = b
    if not pf.find_path(sp) or len(sp.points) < 2:
        return None
    return np.array(sp.points, dtype=np.float64)


def _densify(poly: np.ndarray, step: float):
    """Points every `step` metres along a polyline, each with the heading of its segment."""
    out = []
    carry = 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        seg = b - a
        L = float(np.linalg.norm(seg[[0, 2]]))
        if L < 1e-6:
            continue
        heading = yaw_towards(seg)
        s = carry
        while s < L:
            out.append((a + seg * (s / L), heading))
            s += step
        carry = s - L
    out.append((poly[-1], out[-1][1] if out else 0.0))
    return out


def generate(pf, tcfg: dict, seed: int) -> list[tuple[np.ndarray, float]]:
    rng = np.random.default_rng(seed)
    pf.seed(seed)
    pts = _sample_points(pf, 3000)
    if len(pts) < tcfg["num_waypoints"]:
        raise RuntimeError("Too few navigable points; is the navmesh loaded?")
    wps = _greedy_order(_farthest_point_sampling(pts, tcfg["num_waypoints"], rng))

    step = tcfg["step_m"]
    max_turn = np.deg2rad(tcfg["max_yaw_step_deg"])
    spin = np.deg2rad(tcfg["spin_step_deg"])
    frames: list[tuple[np.ndarray, float]] = []

    def turn_to(pos, yaw, target):
        diff = _wrap(target - yaw)
        while abs(diff) > max_turn:
            yaw = _wrap(yaw + np.sign(diff) * max_turn)
            frames.append((pos.copy(), yaw))
            diff = _wrap(target - yaw)
        return target

    def look_around(pos, yaw):
        for _ in range(int(round(2 * np.pi / spin))):
            yaw = _wrap(yaw + spin)
            frames.append((pos.copy(), yaw))
        return yaw

    pos = wps[0]
    first = _shortest_path(pf, wps[0], wps[1])
    yaw = yaw_towards(first[1] - first[0]) if first is not None else 0.0
    frames.append((pos.copy(), yaw))
    yaw = look_around(pos, yaw)

    for target in wps[1:]:
        path = _shortest_path(pf, pos, target)
        if path is None:
            continue
        for p, heading in _densify(path, step)[1:]:
            yaw = turn_to(p, yaw, heading)
            frames.append((p.copy(), yaw))
        pos = path[-1]
        yaw = look_around(pos, yaw)

    if len(frames) > tcfg["max_frames"]:
        print(f"[trajectory] {len(frames)} frames, truncating to max_frames={tcfg['max_frames']}")
        frames = frames[: tcfg["max_frames"]]
    return frames
