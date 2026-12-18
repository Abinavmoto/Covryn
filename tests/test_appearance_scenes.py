"""End-to-end controls for sampled color cues on perfectly detected boxes."""

import unittest

from benchmarks.detection.appearance import SCENES, evaluate
from benchmarks.detection.occlusion import crossing, evaluate as motion_only


class AppearanceSceneTests(unittest.TestCase):
    def test_controls_with_identical_geometry(self):
        original = motion_only(crossing(), 2)
        reference = evaluate()
        self.assertEqual(reference["motion"], original["covryn"])
        self.assertEqual(evaluate(), reference)

        def boxes(result):
            return [sorted(o["bbox"] for o in f["objects"]) for f in result["frames"]]

        expected = {
            "crossing": (2, 0),
            "reversal": (0, 0),
            "same_color": (2, 2),
            "missing": (2, 2),
            "changed_color": (0, 2),
        }
        for scene in SCENES:
            with self.subTest(scene=scene):
                result = evaluate(scene)
                self.assertEqual(boxes(result), boxes(reference))
                self.assertEqual(result, evaluate(scene, alternate=True))
                for name, count in zip(("motion", "appearance"), expected[scene]):
                    self.assertEqual(result[name]["matched"], 40)
                    self.assertEqual(result[name]["id_switches"], count)
                if scene in ("missing", "same_color"):
                    for frame in result["frames"]:
                        for obj in frame["objects"]:
                            self.assertEqual(obj["motion_id"], obj["appearance_id"])

    def test_samples_come_from_visible_pixels(self):
        for scene in SCENES:
            with self.subTest(scene=scene):
                for frame in evaluate(scene)["frames"]:
                    for obj in frame["objects"]:
                        expected = None if scene == "missing" else obj["rgb"]
                        self.assertEqual(obj["sample_rgb"], expected)

    def test_changed_colors_make_the_reversal_indistinguishable(self):
        # Both scenes must present exactly the same box/color pairs to the
        # tracker. Their ground truth differs, so one answer must be wrong.
        def evidence(scene):
            return [sorted((o["bbox"], o["sample_rgb"], o["appearance_id"])
                           for o in frame["objects"]) for frame in evaluate(scene)["frames"]]

        self.assertEqual(evidence("crossing"), evidence("changed_color"))


if __name__ == "__main__":
    unittest.main()
