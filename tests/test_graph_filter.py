import unittest

import numpy as np

from lifelong.change.graph_filter import (
    filter_graph_consistent_detections,
    filter_changed_points_by_verified_detections,
)


class GraphFilterTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {
            "filter_unlabelled_by_shape": True,
            "min_centre_height": 0.10,
            "max_centre_height": 1.80,
            "min_vertical_extent": 0.10,
            "max_vertical_extent": 1.90,
        }

    def test_stable_graph_identity_is_suppressed_but_moved_is_kept(self):
        stable_removed = {"type": "removed", "instance_object": "plant", "num_points": 100}
        stable_added = {"type": "added", "instance_object": "plant", "num_points": 50}
        moved = {"type": "moved", "instance_object": "chair", "num_points": 200}
        kept, info = filter_graph_consistent_detections(
            [stable_removed, stable_added, moved], ["plant", "table"], 0.0, self.cfg
        )
        self.assertEqual(kept, [moved])
        self.assertEqual(info["suppressed_by_reason"], {"stable_graph_identity": 2})

    def test_unlabelled_implausible_shape_is_suppressed(self):
        thin_plane = {
            "type": "added", "instance_object": None,
            "centroid": [0.0, 0.6, 0.0],
            "bbox_min": [-1.0, 0.59, -1.0],
            "bbox_max": [1.0, 0.61, 1.0],
        }
        kept, info = filter_graph_consistent_detections(
            [thin_plane], [], 0.0, self.cfg
        )
        self.assertEqual(kept, [])
        self.assertEqual(info["suppressed_by_reason"], {"unlabelled_too_thin": 1})

    def test_unlabelled_plausible_object_is_retained(self):
        plausible = {
            "type": "added", "instance_object": None,
            "centroid": [0.0, 0.6, 0.0],
            "bbox_min": [-0.3, 0.1, -0.3],
            "bbox_max": [0.3, 1.1, 0.3],
        }
        kept, info = filter_graph_consistent_detections(
            [plausible], [], 0.0, self.cfg
        )
        self.assertEqual(kept, [plausible])
        self.assertEqual(info["suppressed_detections"], 0)

    def test_missing_geometry_is_preserved_for_review(self):
        incomplete = {"type": "added", "instance_object": None}
        kept, _ = filter_graph_consistent_detections(
            [incomplete], [], 0.0, self.cfg
        )
        self.assertEqual(kept, [incomplete])

    def test_map_update_uses_only_verified_moved_object_geometry(self):
        removed = np.array([[0.0, 0.5, 0.0], [5.0, 0.5, 5.0]])
        added = np.array([[2.0, 0.5, 2.0], [-5.0, 0.5, -5.0]])
        moved = {
            "type": "moved",
            "components": {
                "removed": {"bbox_min": [-0.2, 0.2, -0.2], "bbox_max": [0.2, 0.8, 0.2]},
                "added": {"bbox_min": [1.8, 0.2, 1.8], "bbox_max": [2.2, 0.8, 2.2]},
            },
        }
        filtered, info = filter_changed_points_by_verified_detections(
            (removed, added), [moved], margin_m=0.05
        )
        np.testing.assert_allclose(filtered[0], removed[:1])
        np.testing.assert_allclose(filtered[1], added[:1])
        self.assertEqual(info["removed_points_excluded"], 1)
        self.assertEqual(info["added_points_excluded"], 1)

    def test_empty_verified_detections_prevent_any_map_change(self):
        changed = (np.array([[0.0, 0.5, 0.0]]), np.array([[1.0, 0.5, 1.0]]))
        filtered, info = filter_changed_points_by_verified_detections(changed, [])
        self.assertEqual(len(filtered[0]), 0)
        self.assertEqual(len(filtered[1]), 0)
        self.assertEqual(info["removed_points_kept"], 0)
        self.assertEqual(info["added_points_kept"], 0)


if __name__ == "__main__":
    unittest.main()
