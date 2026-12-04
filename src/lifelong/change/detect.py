"""Change detection between two sessions that share one world frame (simulation, exact poses).

Idea:
  * Surfaces of each session come from the TSDF map (src/lifelong/mapping/tsdf.py): surface points
    where the TSDF crosses zero and the voxel was observed at least `weight_threshold` times.
  * A surface point of the reference is REMOVED if the query session's cameras saw through it:
    their depth at that pixel lies at least `free_margin` behind the point, in at least `min_free`
    frames, and in at least `min_ratio` of the frames that saw anything there (free vs still occupied).
  * A surface point of the query is ADDED by the same test against the reference's cameras.
  * Points never seen by the other session give no evidence, so they are never reported (that is
    the "observed in both" requirement).
  * Changed points are grouped into clusters on a coarse voxel grid; each cluster is one detection.

Testing visibility with the depth images (instead of TSDF free-space values) matters because Open3D
only stores voxels near observed surfaces: the air where a removed object stood is usually not stored.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage

from lifelong.common.session import load_poses
from .uncertainty import adaptive_margins, load_pose_uncertainty

# --------------------------------------------------------------------------- surfaces


def _pkey(poses_file):
    return "" if not poses_file else "_" + os.path.splitext(os.path.basename(poses_file))[0]


def _sname(session):
    """Session name for cache files, unique per folder (two roots can both contain e.g. 'A')."""
    import hashlib
    full = os.path.abspath(session)
    return f"{os.path.basename(os.path.normpath(full))}_{hashlib.md5(full.encode()).hexdigest()[:6]}"


def _transform_points(pos: np.ndarray, transform: np.ndarray | None) -> np.ndarray:
    if transform is None:
        return pos
    return pos @ transform[:3, :3].T + transform[:3, 3]


def surface_points(session: str, cfg: dict, cache_dir: str | None = None,
                   poses_file: str | None = None, pose_transform: np.ndarray | None = None):
    """(positions (N,3), colours (N,3) uint8) of the session's surface, from the TSDF or raw depth.

    poses_file: which pose file of the session to fuse with (default: poses.npy, else rtabmap_poses.npy).
    """
    name = _sname(session)
    key = (f"{cfg['surface']}_v{int(cfg['voxel_size'] * 1000)}mm_e{cfg['tsdf_every']}"
           f"_d{int(cfg['depth_max'] * 100)}{_pkey(poses_file)}")
    path = os.path.join(cache_dir, f"surface_{name}_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        return _transform_points(z["pos"], pose_transform), z["col"]
    if cfg["surface"] == "tsdf":
        from lifelong.mapping.tsdf import TSDFConfig, integrate_session
        tcfg = TSDFConfig(voxel_size=cfg["voxel_size"], depth_max=cfg["depth_max"],
                          weight_threshold=cfg["weight_threshold"], every_k_frames=cfg["tsdf_every"],
                          block_count=cfg.get("block_count", 10000))
        if poses_file:
            vbg = integrate_session(session, cfg=tcfg, poses_file=poses_file)
        else:
            vbg = integrate_session(session, cfg=tcfg)
        pcd = vbg.extract_point_cloud(weight_threshold=cfg["weight_threshold"])
        pos = pcd.point.positions.numpy().astype(np.float32)
        try:
            col = pcd.point.colors.numpy()
        except Exception:  # no colour attribute
            col = np.zeros_like(pos)
        col = np.clip(col * (255.0 if col.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        # one point per voxel (zero crossings give several per voxel)
        _, keep = np.unique(np.floor(pos / cfg["voxel_size"]).astype(np.int64), axis=0, return_index=True)
        pos, col = pos[keep], col[keep]
    else:  # raw back-projected depth, voxel-downsampled (no Open3D needed; used for tests)
        pos, col = _backproject_session(session, cfg["voxel_size"], cfg["depth_max"], cfg["tsdf_every"], poses_file)
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(path, pos=pos, col=col)
    return _transform_points(pos, pose_transform), col


def _backproject_session(session, voxel, depth_max, every, poses_file=None, stride=2):
    K = json.load(open(os.path.join(session, "intrinsics.json")))
    poses, valid = load_poses(session, poses_file)
    P, C = [], []
    for i in range(0, len(poses), every):
        if not valid[i]:
            continue
        d = _depth(session, i)
        rgb = np.asarray(Image.open(os.path.join(session, "rgb", f"{i:06d}.png")).convert("RGB"))
        v, u = np.mgrid[0:d.shape[0]:stride, 0:d.shape[1]:stride]
        z = d[v, u]
        m = (z > 0.1) & (z < depth_max)
        u, v, z = u[m], v[m], z[m]
        pc = np.stack([(u - K["cx"]) * z / K["fx"], (v - K["cy"]) * z / K["fy"], z], axis=1)
        P.append(pc @ poses[i][:3, :3].T + poses[i][:3, 3])
        C.append(rgb[v, u])
    P, C = np.concatenate(P), np.concatenate(C)
    _, keep = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)
    return P[keep].astype(np.float32), C[keep]


def _depth(session, i):
    return np.asarray(Image.open(os.path.join(session, "depth", f"{i:06d}.png")), dtype=np.float32) / 1000.0


# --------------------------------------------------------------------------- visibility test


def visibility_votes(pts: np.ndarray, other: str, cfg: dict,
                     poses_file: str | None = None,
                     pose_transform: np.ndarray | None = None,
                     pose_uncertainty: np.ndarray | None = None):
    """For each point, count frames of the `other` session that saw through it (free) or saw it (occupied)."""
    K = json.load(open(os.path.join(other, "intrinsics.json")))
    poses, valid = load_poses(other, poses_file)
    if pose_transform is not None:
        poses = np.einsum("ij,njk->nik", pose_transform, poses)
    uncertainty = (load_pose_uncertainty(other, len(poses), cfg)
                   if pose_uncertainty is None else np.asarray(pose_uncertainty))
    n = len(pts)
    free = np.zeros(n, np.int32)
    occ = np.zeros(n, np.int32)
    kernel = np.ones((3, 3), np.uint8)
    pts = pts.astype(np.float64)
    for i in range(0, len(poses), cfg["vis_every"]):
        if not valid[i]:
            continue
        d = _depth(other, i)
        # Conservative depth for the "seen through" test: nearest depth in a 3x3 window, so pixels on
        # an object's silhouette (where the background shows through next to it) don't count as free.
        d_near = cv2.erode(d, kernel)
        d_near[cv2.erode((d > 0.1).astype(np.uint8), kernel) == 0] = 0
        T = poses[i]
        pc = (pts - T[:3, 3]) @ T[:3, :3]
        z = pc[:, 2]
        ok = (z > 0.1) & (z < cfg["depth_max"])
        idx = np.nonzero(ok)[0]
        u = np.round(pc[idx, 0] / z[idx] * K["fx"] + K["cx"]).astype(np.int64)
        v = np.round(pc[idx, 1] / z[idx] * K["fy"] + K["cy"]).astype(np.int64)
        inb = (u >= 0) & (u < d.shape[1]) & (v >= 0) & (v < d.shape[0])
        idx, u, v, zz = idx[inb], u[inb], v[inb], z[idx][inb]
        dn = d_near[v, u]
        dd = d[v, u]
        free_margin, occ_tol = adaptive_margins(zz, cfg, uncertainty[i])
        f = (dn > 0.1) & (dn > zz + free_margin)
        o = (dd > 0.1) & (np.abs(dd - zz) < occ_tol)
        free[idx[f]] += 1
        occ[idx[o]] += 1
    return free, occ


def changed_mask(free, occ, cfg):
    seen = free + occ
    ratio = np.divide(free, seen, out=np.zeros(len(free)), where=seen > 0)
    return (free >= cfg["min_free"]) & (ratio >= cfg["min_ratio"])


def confirmed_surface(session: str, cfg: dict, cache_dir: str | None = None,
                      poses_file: str | None = None,
                      pose_transform: np.ndarray | None = None,
                      pose_uncertainty: np.ndarray | None = None):
    """Surface points that the session's own depth images confirm.

    TSDF zero crossings are not always on a real surface: thin structures (shelves, table tops, frames)
    come out shifted, and object edges in front of a far background leave floating 'ghost' surfaces.
    Two sessions get these artefacts in different places, which looks like change. A point is kept only
    if its own session saw it on a surface in >= self_min_occ frames and saw through it in less than
    self_max_free_ratio of the frames that saw anything there.
    Returns (positions, colours, number of points before filtering).
    """
    pos, col = surface_points(session, cfg, cache_dir, poses_file, pose_transform)
    if not cfg.get("self_filter", True):
        return pos, col, len(pos)
    name = _sname(session)
    key = (f"{cfg['surface']}_v{int(cfg['voxel_size'] * 1000)}mm_e{cfg['tsdf_every']}_vis{cfg['vis_every']}"
           f"_m{int(cfg['free_margin'] * 1000)}_o{int(cfg['occ_tol'] * 1000)}"
           f"_s{cfg['self_min_occ']}_{int(cfg['self_max_free_ratio'] * 100)}"
           f"_d{int(cfg['depth_max'] * 100)}{_pkey(poses_file)}")
    # A custom per-frame uncertainty changes the self-consistency decision, so do not reuse an
    # exact-pose mask. Surface extraction itself remains safely cached.
    path = (os.path.join(cache_dir, f"confirmed_{name}_{key}.npy")
            if cache_dir and pose_uncertainty is None else None)
    if path and os.path.exists(path):
        keep = np.load(path)
    else:
        free, occ = visibility_votes(pos, session, cfg, poses_file, pose_transform, pose_uncertainty)
        seen = free + occ
        ratio = np.divide(free, seen, out=np.ones(len(free)), where=seen > 0)
        keep = (occ >= cfg["self_min_occ"]) & (ratio < cfg["self_max_free_ratio"])
        if path:
            os.makedirs(cache_dir, exist_ok=True)
            np.save(path, keep)
    return pos[keep], col[keep], len(pos)


# --------------------------------------------------------------------------- clustering


def cluster(pts: np.ndarray, cfg: dict):
    """Connected components of changed points on a coarse grid. Returns list of index arrays."""
    if len(pts) == 0:
        return []
    g = cfg["cluster_voxel"]
    lo = pts.min(axis=0) - 2 * g
    ijk = np.floor((pts - lo) / g).astype(np.int64)
    shape = ijk.max(axis=0) + 3
    grid = np.zeros(shape, bool)
    grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    if cfg.get("dilate", 1) > 0:
        grid = ndimage.binary_dilation(grid, iterations=cfg["dilate"])
    labels, n = ndimage.label(grid, structure=ndimage.generate_binary_structure(3, 3))
    lab = labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
    out = []
    for k in range(1, n + 1):
        idx = np.nonzero(lab == k)[0]
        if len(idx) < cfg["min_cluster_points"]:
            continue
        ext = pts[idx].max(axis=0) - pts[idx].min(axis=0)
        if ext.max() < cfg["min_cluster_extent"]:
            continue
        out.append(idx)
    return out


# --------------------------------------------------------------------------- seed and grow


def floor_height(pts: np.ndarray, bin_size: float = 0.02) -> float:
    """Floor level (y up): the densest horizontal slab among the lowest 30% of surface points."""
    y = pts[:, 1]
    low = y[y <= np.percentile(y, 30)]
    if len(low) == 0:
        return float(np.min(y))
    hist, edges = np.histogram(low, bins=np.arange(low.min(), low.max() + 2 * bin_size, bin_size))
    k = int(np.argmax(hist))
    return float((edges[k] + edges[k + 1]) / 2)


def grow_objects(pts: np.ndarray, seeds: list[np.ndarray], floor_y: float, cfg: dict):
    """Grow each seed (indices of changed points in `pts`) to the whole object it belongs to.

    A small move only flags the parts of an object that moved into previously empty space, so detections are
    fragments. Here each fragment is used as a seed: within a window around it (seed box + grow_margin), floor
    points are dropped, the remaining surface is voxelised (grow_voxel) and split into connected components, and
    every component that touches the seed is taken as the object. Seeds of the same type whose grown objects share
    voxels are merged into one object. If growth leaks into large structure (object larger than
    max_object_extent, e.g. a wall the object touches), the seed alone is kept.

    Returns a list of (grown index array, list of seed indices merged into it, grew: bool).
    """
    g, margin, fcut = cfg["grow_voxel"], cfg["grow_margin"], cfg["floor_cut"]
    max_ext = cfg["max_object_extent"]
    above = pts[:, 1] > floor_y + fcut
    grown, vox_sets = [], []
    for s in seeds:
        lo = pts[s].min(axis=0) - margin
        hi = pts[s].max(axis=0) + margin
        win = np.nonzero(np.all((pts >= lo) & (pts <= hi), axis=1) & above)[0]
        region, ok = s, False
        if len(win):
            ijk = np.floor((pts[win] - lo) / g).astype(np.int64)
            grid = np.zeros(ijk.max(axis=0) + 1, bool)
            grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
            labels, _ = ndimage.label(grid, structure=ndimage.generate_binary_structure(3, 3))
            lab = labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
            in_win = np.isin(win, s)
            seed_labels = np.unique(lab[in_win])
            seed_labels = seed_labels[seed_labels > 0]
            # A component that reaches the window's sides or top is part of larger structure (a wall, a long
            # counter the object touches): don't grow into it.
            top = np.floor((hi - lo) / g).astype(np.int64)  # last cell index of the window itself
            keep = []
            for L in seed_labels:
                cell = ijk[lab == L]
                edge = (cell[:, 0].min() <= 0 or cell[:, 2].min() <= 0 or cell[:, 0].max() >= top[0]
                        or cell[:, 2].max() >= top[2] or cell[:, 1].max() >= top[1])
                if not edge:
                    keep.append(L)
            cand = win[np.isin(lab, keep)] if keep else np.zeros(0, np.int64)
            if len(cand):
                ext = pts[cand].max(axis=0) - pts[cand].min(axis=0)
                if ext.max() <= max_ext:
                    region, ok = np.union1d(cand, s), True
        grown.append([region, [s], ok])
        vox_sets.append(set(map(tuple, np.floor(pts[region] / g).astype(np.int64))))

    # Merge fragments of the same object: they share voxels, or one sits above the other (their floor footprints
    # overlap by >= merge_footprint of the smaller one). The second rule joins e.g. a chair's seat and base when the
    # thin post between them is missing from the TSDF.
    def footprint_overlap(a, b):
        pa, pb = pts[a], pts[b]
        lo = np.maximum(pa[:, [0, 2]].min(0), pb[:, [0, 2]].min(0))
        hi = np.minimum(pa[:, [0, 2]].max(0), pb[:, [0, 2]].max(0))
        inter = np.prod(np.clip(hi - lo, 0, None))
        area = lambda p: np.prod(p[:, [0, 2]].max(0) - p[:, [0, 2]].min(0)) + 1e-9  # noqa: E731
        return inter / min(area(pa), area(pb))

    fp = cfg.get("merge_footprint", 0.5)
    merged = True
    while merged:
        merged = False
        for i in range(len(grown)):
            for j in range(i + 1, len(grown)):
                if vox_sets[i] & vox_sets[j] or footprint_overlap(grown[i][0], grown[j][0]) >= fp:
                    grown[i][0] = np.union1d(grown[i][0], grown[j][0])
                    grown[i][1] += grown[j][1]
                    grown[i][2] = grown[i][2] or grown[j][2]
                    vox_sets[i] |= vox_sets[j]
                    del grown[j], vox_sets[j]
                    merged = True
                    break
            if merged:
                break
    return [tuple(x) for x in grown]


def describe(pts, idx, kind):
    p = pts[idx]
    lo, hi = p.min(axis=0), p.max(axis=0)
    return {"type": kind, "centroid": p.mean(axis=0).round(4).tolist(), "bbox_min": lo.round(4).tolist(),
            "bbox_max": hi.round(4).tolist(), "num_points": int(len(idx)),
            "largest_side": float(np.round((hi - lo).max(), 3))}


# --------------------------------------------------------------------------- metrics


def size_class(gt: dict) -> str:
    lo = gt.get("old_bbox_min", gt["bbox_min"])
    hi = gt.get("old_bbox_max", gt["bbox_max"])
    side = max(np.array(hi) - np.array(lo))
    return "small" if side < 0.7 else ("medium" if side <= 1.2 else "large")


def match(clusters: list[dict], gts: list[dict], margin: float = 0.10):
    """Perform geometry-gated, one-to-one assignment between detections and ground truth.

    Instance identity is a tie-breaker, not a substitute for spatial validation. Moved detections
    must agree with both the old and new ground-truth boxes. Hungarian assignment ensures that a
    single GT object cannot make multiple detections count as true positives.
    """
    from scipy.optimize import linear_sum_assignment

    for c in clusters:
        c["match"] = None
    if not clusters or not gts:
        return set()

    # Invalid pairs remain prohibitively expensive and can never be assigned.
    invalid = 1e12
    costs = np.full((len(clusters), len(gts)), invalid, dtype=np.float64)
    for i, c in enumerate(clusters):
        for j, g in enumerate(gts):
            if g.get("type") != c.get("type"):
                continue
            if c["type"] == "moved":
                required = ("old_centroid", "new_centroid")
                gt_required = ("old_bbox_min", "old_bbox_max", "new_bbox_min", "new_bbox_max")
                if not all(k in c for k in required) or not all(k in g for k in gt_required):
                    continue
                old, new = np.asarray(c["old_centroid"]), np.asarray(c["new_centroid"])
                old_lo, old_hi = np.asarray(g["old_bbox_min"]) - margin, np.asarray(g["old_bbox_max"]) + margin
                new_lo, new_hi = np.asarray(g["new_bbox_min"]) - margin, np.asarray(g["new_bbox_max"]) + margin
                valid = (np.all(old >= old_lo) and np.all(old <= old_hi)
                         and np.all(new >= new_lo) and np.all(new <= new_hi))
                distance = (np.linalg.norm(old - (old_lo + old_hi) / 2)
                            + np.linalg.norm(new - (new_lo + new_hi) / 2))
            else:
                if "centroid" not in c or not all(k in g for k in ("bbox_min", "bbox_max")):
                    continue
                centre = np.asarray(c["centroid"])
                lo, hi = np.asarray(g["bbox_min"]) - margin, np.asarray(g["bbox_max"]) + margin
                valid = np.all(centre >= lo) and np.all(centre <= hi)
                distance = np.linalg.norm(centre - (lo + hi) / 2)
            if valid:
                # Small deterministic preference for the correct semantic identity, after geometry gates.
                identity_bonus = 1e-6 if c.get("instance_object") == g.get("object") else 0.0
                costs[i, j] = max(0.0, float(distance) - identity_bonus)

    rows, cols = linear_sum_assignment(costs)
    for i, j in zip(rows, cols):
        if costs[i, j] < invalid:
            clusters[i]["match"] = gts[j]["object"]
    found = {c["match"] for c in clusters if c["match"]}
    return found


def metrics(clusters, gts, margin=0.10):
    found = match(clusters, gts, margin)
    tp_clusters = sum(1 for c in clusters if c["match"])
    n_c = len(clusters)
    precision = tp_clusters / n_c if n_c else (1.0 if not gts else 0.0)
    recall = len(found) / len(gts) if gts else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if gts and (precision + recall) > 0 else float("nan")
    by_size = {}
    for s in ("small", "medium", "large"):
        gs = [g for g in gts if size_class(g) == s]
        if gs:
            by_size[s] = (sum(g["object"] in found for g in gs), len(gs))
    # Extra detections carrying the identity of an already matched GT are duplicates and remain FPs.
    dup = sum(1 for c in clusters if not c["match"] and c.get("instance_object") in found)
    return {"clusters": n_c, "true_pos_clusters": tp_clusters, "false_pos_clusters": n_c - tp_clusters,
            "duplicate_clusters": dup, "gt": len(gts), "gt_found": len(found),
            "precision": precision, "recall": recall, "f1": f1, "recall_by_size": by_size,
            "missed": [g["object"] for g in gts if g["object"] not in found]}
