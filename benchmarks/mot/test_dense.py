"""Dense benchmark input and adapter checks without dataset downloads."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import dense


class DenseTests(unittest.TestCase):
    def test_published_run_and_target_boundaries(self):
        archive = dense.ARCHIVE.read_bytes()
        old = json.loads(archive)["groups"]["mot20"]["scores"]
        report = json.loads(dense.ARCHIVE.with_name("dense_results.json").read_bytes())
        self.assertEqual(report["baseline"]["sha256"], sha256(archive).hexdigest())
        new = report["scores"]["dense"]
        dense.check_target(new, old)
        tie = dict(new["COMBINED_SEQ"], IDSW=old["ocsort"]["COMBINED_SEQ"]["IDSW"])
        with self.assertRaisesRegex(ValueError, "fewer total"):
            dense.check_target(dict(new, COMBINED_SEQ=tie), old)
        name = dense.SPLITS["mot20"][0]
        scene = old["unscored"][name]
        missed = dict(scene, TP=scene["TP"] - 1, FN=scene["FN"] + 1)
        with self.assertRaisesRegex(ValueError, "Recall fell"):
            dense.check_target({**new, name: missed}, old)

    def test_archive_rejects_reordered_rows_and_changed_labels_or_metadata(self):
        rows = [b"1,-1,10,10,8,20,0\n", b"1,-1,40,10,8,20,0\n"]
        originals = [
            ("detector_sha256", "det/det.txt", b"".join(rows)),
            ("labels_sha256", "gt/gt.txt", b"labels"),
            ("metadata_sha256", "seqinfo.ini", b"info"),
        ]
        with TemporaryDirectory() as folder, patch.dict(dense.SPLITS, mot20=["sample"]):
            root = Path(folder)
            reference = {}
            for field, name, content in originals:
                path = root / "sample" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                reference[field] = sha256(content).hexdigest()
            dense.check_inputs(root, {"sample": reference})
            for _, name, content in originals:
                path = root / "sample" / name
                path.write_bytes(b"".join(reversed(rows)) if name == "det/det.txt" else b"changed")
                with self.assertRaisesRegex(ValueError, "Changed"):
                    dense.check_inputs(root, {"sample": reference})
                path.write_bytes(content)

    def test_dense_uses_source_pixels_original_scores_and_order(self):
        with patch.object(dense.MultiObjectTracker, "for_video") as create:
            create.return_value.update.return_value = []
            update = dense.factory("dense", 25, 1920, 1080)
            create.assert_called_once_with(width=1920, height=1080, fps=25, dense=True, unscored=True)
            rows = np.array([[80., 60., 100., 90., 0.], [10., 14., 50., 60., 1.]])
            rows.flags.writeable = False
            update(np.empty((0, 5)))
            update(rows)
            create.return_value.update.assert_called_with(
                1 / 25, rows[:, :4].tolist(), scores=[0., 1.], class_ids=[1, 1],
            )
