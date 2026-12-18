"""Synthetic controls for paired person-frame checks."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .paired import changes, trace


@unittest.skipUnless(find_spec("trackeval"), "requires optional TrackEval")
class PairedTests(unittest.TestCase):
    def test_opposite_coverage_changes_hide_a_gap(self):
        # The gap moves from person A to person B. A also gains frame 4.
        # Removing false track 1 renumbers both remaining IDs in TrackEval.
        streams = {
            "old": ("ABCD", "B", "AB", "B"),
            "new": ("ABD", "A", "AB", "AB"),
        }
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            seq = root / "scene"
            (seq / "gt").mkdir(parents=True)
            (seq / "seqinfo.ini").write_text("[Sequence]\nseqLength=4\n")
            (seq / "gt" / "gt.txt").write_text("".join(
                f"{frame},{person},{x},10,10,10,1,{kind},1\n"
                for frame in range(1, 5)
                for person, x, kind in ((17, 10, 1), (23, 30, 1), (48, 70, 8))
            ))
            tracks = {}
            for method, rows in streams.items():
                data = root / method / "data"
                data.mkdir(parents=True)
                (data / "scene.txt").write_text("".join(
                    f"{frame},{identity},{x},10,10,10,1,-1,-1,-1\n"
                    for frame, row in enumerate(rows, 1)
                    for key, identity, x in (("A", 9, 10), ("B", 7, 30), ("C", 1, 50), ("D", 4, 70))
                    if key in row
                ))
                tracks[method] = trace(root, root, "scene", method, "MOT17")
        old, new = tracks["old"], tracks["new"]
        self.assertEqual(old.status[:4].tolist(), [1, 1, 0, -1])
        self.assertEqual(old.counts, dict(TP=6, FP=1, FN=2, IDSW=0, Frag=1))
        self.assertEqual(new.counts, dict(TP=7, FP=0, FN=1, IDSW=0, Frag=1))
        diff = changes(old, new, same_tracker=True)
        self.assertEqual((diff["gained"], diff["lost"], diff["retained"]), (2, 1, 5))
        self.assertEqual((diff["same_id"], diff["changed_id"]), (5, 0))
        self.assertEqual((diff["people_worse_TP"], diff["people_worse_Frag"]), (1, 1))
        self.assertEqual((diff["added_Frag"], diff["removed_Frag"]), (1, 1))
        self.assertNotIn("same_id", changes(old, new, same_tracker=False))
        new.tracker[0] = 101
        self.assertEqual(changes(old, new, same_tracker=True)["changed_id"], 1)
        new.keys[0, 1] += 1
        with self.assertRaisesRegex(ValueError, "person-frames"):
            changes(old, new, same_tracker=True)
