"""Synthetic MOT15 rows exercise the public detector and TrackEval contracts."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec("trackeval"), "requires optional TrackEval")
class Mot15TraceTests(unittest.TestCase):
    def test_world_x_is_not_a_class_and_only_marked_people_are_evaluated(self):
        from ...evaluate import evaluate
        from ...trials.paired import trace

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene = root / "scene"
            (scene / "gt").mkdir(parents=True)
            (scene / "seqinfo.ini").write_text("[Sequence]\nseqLength=3\n")
            # World X can resemble a distractor class or lie outside any class range.
            (scene / "gt/gt.txt").write_text("".join(
                f"{t},42,10,10,10,10,1,8,4,0\n"
                f"{t},11,30,10,10,10,0,1,2,0\n"
                f"{t},17,50,10,10,10,1,-23.75,3,0\n"
                for t in range(1, 4)
            ))
            data = root / "test/data"
            data.mkdir(parents=True)
            # 42 disappears for one frame, then returns under a different ID.
            # The prediction on the zero-marked row is still a false positive.
            (data / "scene.txt").write_text(
                "1,31,10,10,10,10,1,-1,-1,-1\n"
                "1,19,50,10,10,10,1,-1,-1,-1\n"
                "2,79,30,10,10,10,1,-1,-1,-1\n"
                "2,19,50,10,10,10,1,-1,-1,-1\n"
                "3,19,50,10,10,10,1,-1,-1,-1\n"
                "3,51,10,10,10,10,1,-1,-1,-1\n"
            )
            run = trace(root, root, "scene", "test", "MOT15")
            scores = evaluate(root, root, ["scene"], ["test"], benchmark="MOT15",
                              include_tp=True, include_frag=True)["test"]["scene"]
        self.assertEqual(run.keys.tolist(), [[t, p] for t in range(1, 4) for p in (42, 17)])
        self.assertEqual(run.tracker.tolist(), [31, 19, -1, 19, 51, 19])
        self.assertEqual(run.status.tolist(), [1, 1, 0, 1, 1, 1])
        self.assertEqual(run.counts, dict(TP=5, FP=1, FN=1, IDSW=1, Frag=1))
        self.assertEqual(run.counts, {k: scores[k] for k in run.counts})


@unittest.skipUnless(all(find_spec(m) for m in ("cv2", "covryn", "scipy")),
                     "requires optional visual benchmark dependencies")
class Mot15DetectionTests(unittest.TestCase):
    def test_image_coordinates_fixed_score_scale_and_empty_frames(self):
        from .inputs import detections

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "det.txt"
            path.write_text(
                "1,-1,41,2,5,8,0,8.5,2,0\n"
                "1,-1,1,6,3,4,10,-1,-1,-1\n"
                "3,-1,1,6,3,4,-10,-9.5,5,2\n"
            )
            first, empty, last = detections(path, 3)
        np.testing.assert_allclose(first, [[40, 1, 45, 9, 0.5], [0, 5, 3, 9, 1 / (1 + np.exp(-1))]])
        self.assertEqual(empty.shape, (0, 5))
        np.testing.assert_allclose(last, [[0, 5, 3, 9, 1 / (1 + np.exp(1))]])
        self.assertFalse(any(frame.flags.writeable for frame in (first, empty, last)))
