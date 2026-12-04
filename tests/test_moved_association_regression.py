import unittest

from lifelong.change.instances import associate_moved


def cluster(kind, obj, centroid, points=100):
    return {
        "type": kind,
        "instance_object": obj,
        "instance_id": 7,
        "instance_confidence": 1.0,
        "centroid": centroid,
        "bbox_min": [centroid[0] - 0.2, centroid[1] - 0.2, centroid[2] - 0.2],
        "bbox_max": [centroid[0] + 0.2, centroid[1] + 0.2, centroid[2] + 0.2],
        "num_points": points,
        "largest_side": 0.4,
    }


class MovedAssociationRegression(unittest.TestCase):
    def test_only_scene_graph_moved_candidate_is_paired(self):
        chair_old = cluster("removed", "chair", [0.0, 0.0, 0.0])
        chair_new = cluster("added", "chair", [4.4, 0.0, 0.0])
        plant_old = cluster("removed", "plant", [3.69, 2.08, -3.21])
        plant_new = cluster("added", "plant", [3.65, 1.87, -3.22])

        result = associate_moved(
            [chair_old, chair_new, plant_old, plant_new],
            moved_candidates=["chair"],
        )

        moved = [c for c in result if c["type"] == "moved"]
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved[0]["instance_object"], "chair")
        self.assertAlmostEqual(moved[0]["displacement_m"], 4.4, places=3)
        self.assertEqual(sum(c["type"] == "removed" for c in result), 1)
        self.assertEqual(sum(c["type"] == "added" for c in result), 1)

    def test_small_same_identity_shift_is_not_called_moved(self):
        old = cluster("removed", "plant", [3.69, 2.08, -3.21])
        new = cluster("added", "plant", [3.65, 1.87, -3.22])
        result = associate_moved([old, new], min_displacement_m=0.35)
        self.assertEqual([c["type"] for c in result], ["removed", "added"])

    def test_scene_graph_candidate_still_requires_removed_and_added_pair(self):
        old = cluster("removed", "chair", [0.0, 0.0, 0.0])
        new = cluster("added", "chair", [0.1, 0.0, 0.0])
        result = associate_moved([old, new], moved_candidates=["chair"])
        self.assertEqual([c["type"] for c in result], ["removed", "added"])


if __name__ == "__main__":
    unittest.main()
