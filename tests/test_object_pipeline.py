import os
import tempfile
import unittest
import json

import numpy as np
from PIL import Image

from lifelong.change.detect import metrics
from lifelong.change.instances import associate_moved, dominant_instance, label_points
from lifelong.change.map_update import selective_surface_update
from lifelong.change.scene_graph import match_scene_graphs
from lifelong.change.stability import StabilityField
from lifelong.change.uncertainty import adaptive_margins, load_pose_uncertainty

class InstanceTests(unittest.TestCase):
    def test_dominant_instance_ignores_unknown_scene_ids(self):
        mapping = {101: {"object": "chair"}, 202: {"object": "table"}}
        got = dominant_instance([0, 999, 101, 101, 202], mapping)
        self.assertEqual(got["instance_object"], "chair")
        self.assertAlmostEqual(got["instance_confidence"], 2 / 3)

    def test_removed_and_added_same_instance_becomes_moved(self):
        common = {"instance_object": "chair", "instance_id": 101, "instance_confidence": 0.9,
                  "num_points": 20, "largest_side": 0.8}
        removed = {**common, "type": "removed", "centroid": [0, 0, 0],
                   "bbox_min": [-0.1, 0, -0.1], "bbox_max": [0.1, 1, 0.1]}
        added = {**common, "type": "added", "centroid": [1, 0, 0],
                 "bbox_min": [0.9, 0, -0.1], "bbox_max": [1.1, 1, 0.1]}
        got = associate_moved([removed, added])
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["type"], "moved")
        self.assertEqual(got[0]["old_centroid"], [0, 0, 0])
        self.assertEqual(got[0]["new_centroid"], [1, 0, 0])

    def test_multiview_label_uses_instance_and_depth(self):
        with tempfile.TemporaryDirectory() as session:
            os.makedirs(os.path.join(session, "instance"))
            os.makedirs(os.path.join(session, "depth"))
            with open(os.path.join(session, "intrinsics.json"), "w") as f:
                f.write('{"fx": 1, "fy": 1, "cx": 1, "cy": 1, "width": 3, "height": 3}')
            with open(os.path.join(session, "instance_map.json"), "w") as f:
                f.write('{"101": {"object": "chair"}}')
            np.save(os.path.join(session, "poses.npy"), np.eye(4)[None])
            inst = np.zeros((3, 3), np.uint16)
            inst[1, 1] = 101
            depth = np.zeros((3, 3), np.uint16)
            depth[1, 1] = 1000
            Image.fromarray(inst).save(os.path.join(session, "instance", "000000.png"))
            Image.fromarray(depth).save(os.path.join(session, "depth", "000000.png"))
            got = label_points(np.array([[0.0, 0.0, 1.0]]), session, every=1)
            self.assertEqual(got["instance_object"], "chair")
            self.assertEqual(got["instance_confidence"], 1.0)


class UncertaintyTests(unittest.TestCase):
    def test_uncertainty_increases_change_margins_with_depth(self):
        cfg = {"free_margin": 0.04, "occ_tol": 0.03, "uncertainty_sigma_scale": 2.0}
        free, occupied = adaptive_margins(np.array([1.0, 4.0]), cfg, np.array([0.01, 1.0]))
        self.assertTrue(np.all(free > cfg["free_margin"]))
        self.assertTrue(np.all(occupied > cfg["occ_tol"]))
        self.assertGreater(free[1], free[0])
    def test_pose_uncertainty_uses_fallback_for_refused_and_missing_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            uncertainty_file = os.path.join(directory, "pose_uncertainty.json")

            data = {
                "frames": {
                    "0": {
                        "translation_sigma_m": 0.02,
                        "rotation_sigma_deg": 1.0,
                        "accepted": True,
                    },
                    "1": {
                        "translation_sigma_m": 0.50,
                        "rotation_sigma_deg": 20.0,
                        "accepted": False,
                    },
                },
                "warning": "Heuristic proxy, not a calibrated pose covariance.",
            }

            with open(uncertainty_file, "w") as f:
                json.dump(data, f)

            graph_translation_sigma = 0.10
            graph_rotation_sigma = 5.0

            cfg = {
                "pose_uncertainty_file": uncertainty_file,
                "pose_translation_sigma_m": graph_translation_sigma,
                "pose_rotation_sigma_deg": graph_rotation_sigma,
            }

            got = load_pose_uncertainty("unused_session", 3, cfg)

            expected = np.array([
                [0.02, 1.0],  # Accepted frame: use localisation estimate.
                [0.10, 5.0],  # Refused frame: retain graph fallback.
                [0.10, 5.0],  # Missing frame: retain graph fallback.
            ])

            np.testing.assert_allclose(got, expected)


class SceneGraphTests(unittest.TestCase):
    @staticmethod
    def graph(points):
        return {"nodes": [{"object": name, "centroid": xyz} for name, xyz in points.items()], "edges": []}

    def test_graph_alignment_rejects_moved_object(self):
        ref = {"a": [0, 0, 0], "b": [1, 0, 0], "c": [0, 0, 1], "d": [1, 0, 1]}
        query = {k: (np.asarray(v) + [2, 0, -1]).tolist() for k, v in ref.items()}
        query["d"] = (np.asarray(query["d"]) + [0.8, 0, 0]).tolist()
        got = match_scene_graphs(self.graph(ref), self.graph(query), inlier_threshold=0.1, seed=4)
        self.assertTrue(got["success"])
        self.assertEqual(set(got["inliers"]), {"a", "b", "c"})
        self.assertEqual(got["moved_candidates"], ["d"])
        T = np.asarray(got["transform"])
        self.assertTrue(np.allclose(T[:3, 3], [-2, 0, 1], atol=1e-6))


class StabilityAndMetricsTests(unittest.TestCase):
    def test_stability_field_persists(self):
        field = StabilityField(0.1)
        point = np.array([[0.01, 0.01, 0.01]])
        field.update(point, stable=True, weight=3)
        self.assertGreater(field.probability(point)[0], 0.5)
        field.update(point, stable=False, weight=5)
        self.assertLess(field.probability(point)[0], 0.5)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "field.npz")
            field.save(path)
            self.assertAlmostEqual(StabilityField.load(path).probability(point)[0], field.probability(point)[0])

    def test_moved_object_scores_as_one_object(self):
        detection = {"type": "moved", "instance_object": "chair", "old_centroid": [0, 0, 0],
                     "new_centroid": [1, 0, 0], "num_points": 40}
        gt = {"type": "moved", "object": "chair", "old_bbox_min": [-0.2, -0.2, -0.2],
              "old_bbox_max": [0.2, 0.2, 0.2], "new_bbox_min": [0.8, -0.2, -0.2],
              "new_bbox_max": [1.2, 0.2, 0.2], "bbox_min": [-0.2, -0.2, -0.2],
              "bbox_max": [1.2, 0.2, 0.2]}
        score = metrics([detection], [gt])
        self.assertEqual(score["gt_found"], 1)
        self.assertEqual(score["precision"], 1.0)
        self.assertEqual(score["recall"], 1.0)

    def test_stability_gates_map_update(self):
        field = StabilityField(0.1)
        stable_point = np.array([[0.01, 0.01, 0.01]])
        changed_point = np.array([[1.01, 0.01, 0.01]])
        field.update(stable_point, stable=True, weight=5)
        field.update(stable_point, stable=False, weight=1)
        field.update(changed_point, stable=False, weight=2)
        ref = np.concatenate([stable_point, changed_point])
        updated, info = selective_surface_update(ref, np.empty((0, 3)), ref, field)
        self.assertEqual(len(updated), 1)
        self.assertTrue(np.allclose(updated[0], stable_point[0]))
        self.assertEqual(info["removed_points_applied"], 1)


if __name__ == "__main__":
    unittest.main()
