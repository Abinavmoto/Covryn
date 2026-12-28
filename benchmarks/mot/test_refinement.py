"""Check the refinement benchmark on synthetic detections only."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import refinement as bench


class RefinementTests(unittest.TestCase):
    def test_score_boundaries(self):
        scene = dict(TP=100, FN=20, FP=12, IDSW=5, HOTA=51.2, IDF1=54.1)
        old = {"scene": scene, "COMBINED_SEQ": scene}
        pooled = dict(scene, FP=11)
        new = dict(old, COMBINED_SEQ=pooled)
        bench.check_target(new, old)
        for key, value in (("FP", 12), ("IDSW", 6), ("HOTA", 51.199), ("IDF1", 54.099)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.check_target(dict(new, COMBINED_SEQ={**pooled, key: value}), old)
        with self.assertRaisesRegex(ValueError, "Recall fell on scene"):
            bench.check_target(dict(new, scene=dict(scene, TP=99, FN=21)), old)
        with self.assertRaisesRegex(ValueError, "ground truth"):
            bench.check_target(dict(new, scene=dict(scene, FN=19)), old)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name)
        self.directory = self.output / "sample"
        (self.directory / "det").mkdir(parents=True)
        (self.directory / "seqinfo.ini").write_text(
            "[Sequence]\nname=sample\nseqLength=3\nframeRate=25\nimWidth=640\nimHeight=480\n"
        )
        (self.directory / "det/det.txt").write_text(
            "2,-1,11,21,10,10,.9\n3,-1,4,21,10,10,.8\n3,-1,12,21,10,10,.7\n"
        )
        online = b"".join(f"{i},7,11.000000,21.000000,10.000000,10.000000,1,-1,-1,-1\n".encode("ascii")
                          for i in (2, 3))
        self.reference = dict(frames=3, fps=25, detections=3,
                              output_sha256={"shared_motion": sha256(online).hexdigest()})

    def replay(self, tracker):
        track = SimpleNamespace(id=7, confirmed=True, observed=True, bbox=(10., 20., 20., 30.))
        skipped = [SimpleNamespace(confirmed=False, observed=True), SimpleNamespace(confirmed=True, observed=False)]
        tracker.update.side_effect = [[], [track], [track, *skipped]]
        tracker.associations.side_effect = [
            (), (SimpleNamespace(track_id=7, detection_index=0),), (SimpleNamespace(track_id=7, detection_index=1),),
        ]
        return bench.replay(self.directory, self.output, self.reference, "shared_motion", {"shared_motion": True})

    @patch.object(bench.MultiObjectTracker, "for_video")
    def test_preserves_ids_scores_and_empty_frames_and_uses_exact_association(self, create):
        result = self.replay(create.return_value)
        create.assert_called_once_with(width=640, height=480, fps=25, shared_motion=True)
        create.return_value.update.assert_called_with(
            2 / 25, [[3., 20., 13., 30.], [11., 20., 21., 30.]], scores=[.8, .7], class_ids=[1, 1],
        )
        self.assertEqual(result["frame_id_sha256"], sha256(b"2,7\n3,7\n").hexdigest())
        self.assertEqual(result["rows_by_future_frames"], [1, 1, 0, 0, 0])
        first, last = (self.output / "refined/data/sample.txt").read_text().splitlines()
        self.assertGreater(float(first.split(",")[2]), 11.)  # Only detection index 1 moved right.
        self.assertEqual(float(last.split(",")[2]), 11.)

    @patch.object(bench.MultiObjectTracker, "for_video")
    def test_rejects_dropped_ids_and_changed_baseline(self, create):
        def drop(stream, **kwargs):
            for _, _, payload in stream:
                yield payload, {}

        with patch.object(bench.refinement, "refine_frames", drop), self.assertRaisesRegex(ValueError, "IDs"):
            self.replay(create.return_value)
        self.reference["output_sha256"]["shared_motion"] = "changed"
        with self.assertRaisesRegex(ValueError, "baseline changed"):
            self.replay(create.return_value)


class PairedTests(unittest.TestCase):
    def test_previous_id_beats_better_overlap_until_gate_fails(self):
        import numpy as np

        from .paired import match

        previous = np.array([3])
        gt, ids = np.array([0]), np.array([1, 3])
        for overlap, column in ((.50, 1), (.49, 0)):
            rows, cols = match(np.array([[.95, overlap]]), gt, ids, previous)
            np.testing.assert_array_equal(rows, [0])
            np.testing.assert_array_equal(cols, [column])
            self.assertEqual(previous[0], ids[column])

    def test_distractor_does_not_change_original_pair(self):
        import numpy as np

        from .paired import paired, summary

        original = np.array([[50., 20., 5., 5.], [10., 10., 10., 10.]])
        raw = dict(tracker_dets=[original], tracker_ids=[np.array([4, 5])])
        data = dict(num_gt_ids=1, num_tracker_dets=1, gt_ids=[np.array([0])],
                    tracker_ids=[np.array([0])], tracker_dets=[original[1:]],
                    gt_dets=[original[1:]], similarity_scores=[np.ones((1, 1))])
        dataset = SimpleNamespace(get_raw_seq_data=lambda *_: raw, get_preprocessed_seq_data=lambda *_: data)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sample.txt"
            path.write_text("1,4,10,10,10,10\n1,5,15,10,10,10\n")
            expected = dict(TP=1, FP=0, IDSW=0)
            result = paired(dataset, "dense", "video", path, expected)
            np.testing.assert_allclose(result, [[1, 1/3]])
            self.assertEqual(summary(result)["refined_below_050"], 1)
            path.write_text("1,5,15,10,10,10\n1,4,10,10,10,10\n")
            with self.assertRaisesRegex(ValueError, "identity changed"):
                paired(dataset, "dense", "video", path, expected)
