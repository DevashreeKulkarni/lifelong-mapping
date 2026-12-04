"""Joint object-graph relocalisation and uncertainty-aware change detection.

Each feature remains independently inspectable:
  1. build instance-derived scene graphs;
  2. robustly align them while rejecting moved objects;
  3. carry per-frame localisation uncertainty into geometric change thresholds;
  4. label clusters with instance IDs and associate explicit MOVED detections;
  5. verify object detections against stable scene-graph identities;
  6. update a persistent per-voxel stability field.

Sessions must have been recorded with ``camera.record_instances: true``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from lifelong.change.uncertainty import load_pose_uncertainty
from detect_changes import detect  # noqa: E402
from lifelong.change.detect import metrics  # noqa: E402
from lifelong.change.map_update import selective_surface_update  # noqa: E402
from lifelong.change.graph_filter import (  # noqa: E402
    filter_graph_consistent_detections,
    filter_changed_points_by_verified_detections,
)
from lifelong.change.scene_graph import build_scene_graph, match_scene_graphs, save_scene_graph  # noqa: E402
from lifelong.change.stability import StabilityField  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="sessions")
    ap.add_argument("--ref", default="S1")
    ap.add_argument("--query", nargs="+", default=["S2", "S3"])
    ap.add_argument("--config", default="configs/change.yaml")
    ap.add_argument("--graph-every", type=int, default=5)
    ap.add_argument("--graph-stride", type=int, default=4)
    ap.add_argument("--graph-inlier", type=float, default=0.20)
    ap.add_argument("--graph-only", action="store_true", help="stop after scene-graph alignment")
    ap.add_argument("--out", default="results/joint_object")
    a = ap.parse_args()

    with open(a.config) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join("results", "change", "cache")
    ref_session = os.path.join(a.root, a.ref)
    required = [ref_session, *[os.path.join(a.root, q) for q in a.query]]
    missing_instances = [s for s in required if not os.path.exists(os.path.join(s, "instance_map.json"))]
    if missing_instances:
        ap.error("instance data missing for " + ", ".join(missing_instances)
                 + "; re-record these sessions with camera.record_instances=true")
    reference_graph = build_scene_graph(ref_session, a.graph_every, a.graph_stride)
    save_scene_graph(reference_graph, os.path.join(a.out, f"graph_{a.ref}.json"))

    summary = {}
    stability = StabilityField(float(cfg.get("stability_voxel", 0.05)))
    for query_name in a.query:
        query_session = os.path.join(a.root, query_name)
        query_graph = build_scene_graph(query_session, a.graph_every, a.graph_stride)
        alignment = match_scene_graphs(reference_graph, query_graph, a.graph_inlier)
        save_scene_graph(query_graph, os.path.join(a.out, f"graph_{query_name}.json"))
        item = {"alignment": alignment}
        print(f"\n[{a.ref} <- {query_name}] graph objects: {len(reference_graph['nodes'])} / "
              f"{len(query_graph['nodes'])}; inliers={len(alignment.get('inliers', []))}; "
              f"moved candidates={alignment.get('moved_candidates', [])}")
        if a.graph_only or not alignment["success"]:
            summary[query_name] = item
            continue

        transform = np.asarray(alignment["transform"], dtype=np.float64)
        n_frames = len(np.load(os.path.join(query_session, "poses.npy")))

        # Graph alignment residuals describe object-anchor consistency, not per-frame
        # camera-pose uncertainty. Do not inject them into every visibility test.
        # Habitat recordings use ground-truth poses, so missing per-frame uncertainty
        # defaults to zero; real/localised sessions can provide an explicit file.
        localisation_file = os.path.join(
            "results", "localisation", f"{query_name}_pose_uncertainty.json"
        )
        uncertainty_cfg = dict(cfg)
        uncertainty_cfg["pose_uncertainty_file"] = localisation_file
        uncertainty_cfg["pose_translation_sigma_m"] = 0.0
        uncertainty_cfg["pose_rotation_sigma_deg"] = 0.0

        localisation_uncertainty = load_pose_uncertainty(
            query_session, n_frames, uncertainty_cfg
        )

        # Only use actual per-frame localisation uncertainty for visibility margins.
        # The graph residual remains available in the report as an alignment diagnostic.
        uncertainty = localisation_uncertainty

        localisation_frames = 0
        if os.path.exists(localisation_file):
            with open(localisation_file) as f:
                localisation_data = json.load(f)
            localisation_frames = sum(
                1 for key, value in localisation_data.get("frames", {}).items()
                if 0 <= int(key) < n_frames
                and value.get("accepted", True)
            )
        clusters, ref_map, changed, info = detect(
            ref_session, query_session, cfg, cache,
            query_transform=transform, query_uncertainty=uncertainty,
            moved_candidates=alignment.get("moved_candidates", [])
        )
        with open(os.path.join(query_session, "gt_changes.json")) as f:
            gt = json.load(f)
        raw_clusters = copy.deepcopy(clusters)
        clusters, detection_filter_info = filter_graph_consistent_detections(
            clusters,
            stable_objects=alignment.get("inliers", []),
            floor_y=float(info["floor_y"]),
            cfg=cfg,
        )
        score = metrics(clusters, gt, cfg["match_margin"])

        # Do not let suppressed raw geometric candidates alter the persistent map.
        # Keep only changed points inside the component boxes of verified detections.
        map_changed, map_point_filter_info = filter_changed_points_by_verified_detections(
            changed, clusters,
            margin_m=float(cfg.get("map_update_detection_margin_m", 0.05)),
        )

        voxel = stability.voxel_size
        changed_keys = {tuple(v) for pts in map_changed for v in np.floor(pts / voxel).astype(np.int64)}
        ref_keys = np.floor(ref_map[0] / voxel).astype(np.int64)
        stable_mask = np.array([tuple(v) not in changed_keys for v in ref_keys], dtype=bool)
        stability.update(ref_map[0][stable_mask], stable=True)
        if len(map_changed[0]):
            stability.update(map_changed[0], stable=False)
        if len(map_changed[1]):
            stability.update(map_changed[1], stable=False)
        stability_path = os.path.join(a.out, f"stability_{a.ref}_{query_name}.npz")
        stability.save(stability_path)
        updated_map, update_info = selective_surface_update(
            ref_map[0], map_changed[1], map_changed[0], stability,
            float(cfg.get("max_stability_to_change", 0.45)))
        updated_map_path = os.path.join(a.out, f"persistent_surface_{a.ref}_{query_name}.npz")
        np.savez_compressed(updated_map_path, points=updated_map)
        for graph in (reference_graph, query_graph):
            for node in graph["nodes"]:
                node["stability"] = round(float(stability.probability([node["centroid"]])[0]), 4)
        save_scene_graph(query_graph, os.path.join(a.out, f"graph_{query_name}.json"))

        item.update({"change_info": info, "metrics": score, "detections": clusters,
                     "raw_detections": raw_clusters,
                     "detection_filter": detection_filter_info,
                     "map_update_point_filter": map_point_filter_info,
                     "uncertainty": {
                        "translation_sigma_m": alignment["translation_sigma_m"],
                        "rotation_sigma_deg": alignment["rotation_sigma_deg"],
                        "threshold_sigma_scale": cfg.get("uncertainty_sigma_scale", 2.0),
                        "localisation_file": localisation_file,
                        "localisation_file_found": os.path.exists(localisation_file),
                        "localisation_frames_available": localisation_frames,
                        "total_query_frames": n_frames,
                        "combination": "per-frame localisation proxy only; zero fallback for exact-pose Habitat sessions",
                        "graph_alignment_rmse_m": alignment["translation_sigma_m"],
                        "graph_alignment_rotation_sigma_deg": alignment["rotation_sigma_deg"],
                        "graph_uncertainty_used_for_visibility": False
                    },
                     "stability_field": stability_path,
                     "map_update": {**update_info, "path": updated_map_path}})
        summary[query_name] = item
        print(f"  detections={score['clusters']} (raw={len(raw_clusters)}, "
              f"suppressed={detection_filter_info['suppressed_detections']}) "
              f"precision={score['precision']:.3f} recall={score['recall']:.3f} "
              f"F1={score['f1']:.3f}")

    save_scene_graph(reference_graph, os.path.join(a.out, f"graph_{a.ref}.json"))
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"reference": a.ref, "queries": summary, "config": cfg}, f, indent=2)
    print(f"\nwrote separate graphs, stability fields and {a.out}/summary.json")


if __name__ == "__main__":
    main()
