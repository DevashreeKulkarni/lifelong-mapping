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

# --------------------------------------------------------------------------- surfaces


def surface_points(session: str, cfg: dict, cache_dir: str | None = None):
    """(positions (N,3), colours (N,3) uint8) of the session's surface, from the TSDF or raw depth."""
    name = os.path.basename(os.path.normpath(session))
    key = f"{cfg['surface']}_v{int(cfg['voxel_size'] * 1000)}mm_e{cfg['tsdf_every']}"
    path = os.path.join(cache_dir, f"surface_{name}_{key}.npz") if cache_dir else None
    if path and os.path.exists(path):
        z = np.load(path)
        return z["pos"], z["col"]
    if cfg["surface"] == "tsdf":
        from lifelong.mapping.tsdf import TSDFConfig, integrate_session
        tcfg = TSDFConfig(voxel_size=cfg["voxel_size"], depth_max=cfg["depth_max"],
                          weight_threshold=cfg["weight_threshold"], every_k_frames=cfg["tsdf_every"],
                          block_count=cfg.get("block_count", 10000))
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
        pos, col = _backproject_session(session, cfg["voxel_size"], cfg["depth_max"], cfg["tsdf_every"])
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        np.savez_compressed(path, pos=pos, col=col)
    return pos, col


def _backproject_session(session, voxel, depth_max, every, stride=2):
    K = json.load(open(os.path.join(session, "intrinsics.json")))
    poses = np.load(os.path.join(session, "poses.npy"))
    P, C = [], []
    for i in range(0, len(poses), every):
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


def visibility_votes(pts: np.ndarray, other: str, cfg: dict):
    """For each point, count frames of the `other` session that saw through it (free) or saw it (occupied)."""
    K = json.load(open(os.path.join(other, "intrinsics.json")))
    poses = np.load(os.path.join(other, "poses.npy"))
    n = len(pts)
    free = np.zeros(n, np.int32)
    occ = np.zeros(n, np.int32)
    kernel = np.ones((3, 3), np.uint8)
    pts = pts.astype(np.float64)
    for i in range(0, len(poses), cfg["vis_every"]):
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
        f = (dn > 0.1) & (dn > zz + cfg["free_margin"])
        o = (dd > 0.1) & (np.abs(dd - zz) < cfg["occ_tol"])
        free[idx[f]] += 1
        occ[idx[o]] += 1
    return free, occ


def changed_mask(free, occ, cfg):
    seen = free + occ
    ratio = np.divide(free, seen, out=np.zeros(len(free)), where=seen > 0)
    return (free >= cfg["min_free"]) & (ratio >= cfg["min_ratio"])


def confirmed_surface(session: str, cfg: dict, cache_dir: str | None = None):
    """Surface points that the session's own depth images confirm.

    TSDF zero crossings are not always on a real surface: thin structures (shelves, table tops, frames)
    come out shifted, and object edges in front of a far background leave floating 'ghost' surfaces.
    Two sessions get these artefacts in different places, which looks like change. A point is kept only
    if its own session saw it on a surface in >= self_min_occ frames and saw through it in less than
    self_max_free_ratio of the frames that saw anything there.
    Returns (positions, colours, number of points before filtering).
    """
    pos, col = surface_points(session, cfg, cache_dir)
    if not cfg.get("self_filter", True):
        return pos, col, len(pos)
    name = os.path.basename(os.path.normpath(session))
    key = (f"{cfg['surface']}_v{int(cfg['voxel_size'] * 1000)}mm_e{cfg['tsdf_every']}_vis{cfg['vis_every']}"
           f"_m{int(cfg['free_margin'] * 1000)}_o{int(cfg['occ_tol'] * 1000)}"
           f"_s{cfg['self_min_occ']}_{int(cfg['self_max_free_ratio'] * 100)}")
    path = os.path.join(cache_dir, f"confirmed_{name}_{key}.npy") if cache_dir else None
    if path and os.path.exists(path):
        keep = np.load(path)
    else:
        free, occ = visibility_votes(pos, session, cfg)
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


def describe(pts, idx, kind):
    p = pts[idx]
    lo, hi = p.min(axis=0), p.max(axis=0)
    return {"type": kind, "centroid": p.mean(axis=0).round(4).tolist(), "bbox_min": lo.round(4).tolist(),
            "bbox_max": hi.round(4).tolist(), "num_points": int(len(idx)),
            "largest_side": float(np.round((hi - lo).max(), 3))}


# --------------------------------------------------------------------------- metrics


def size_class(gt: dict) -> str:
    side = max(np.array(gt["bbox_max"]) - np.array(gt["bbox_min"]))
    return "small" if side < 0.7 else ("medium" if side <= 1.2 else "large")


def match(clusters: list[dict], gts: list[dict], margin: float = 0.10):
    """A cluster is a true positive if its type matches and its centroid lies in a GT box grown by `margin`."""
    for c in clusters:
        c["match"] = None
        cen = np.array(c["centroid"])
        best = None
        for j, g in enumerate(gts):
            if g["type"] != c["type"]:
                continue
            lo = np.array(g["bbox_min"]) - margin
            hi = np.array(g["bbox_max"]) + margin
            if np.all(cen >= lo) and np.all(cen <= hi):
                dist = np.linalg.norm(cen - (lo + hi) / 2)
                if best is None or dist < best[0]:
                    best = (dist, j)
        if best is not None:
            c["match"] = gts[best[1]]["object"]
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
    dup = tp_clusters - len(found)
    return {"clusters": n_c, "true_pos_clusters": tp_clusters, "false_pos_clusters": n_c - tp_clusters,
            "duplicate_clusters": dup, "gt": len(gts), "gt_found": len(found),
            "precision": precision, "recall": recall, "f1": f1, "recall_by_size": by_size,
            "missed": [g["object"] for g in gts if g["object"] not in found]}
