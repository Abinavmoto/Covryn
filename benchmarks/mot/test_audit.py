"""Ensure the coverage audit detects gaps that an ID switch count misses."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .evaluate import evaluate


@unittest.skipUnless(find_spec("trackeval"), "requires optional TrackEval")
class AuditTests(unittest.TestCase):
    def test_interruption_with_same_id_despite_better_recall(self):
        # Both people are present throughout. The candidate improves total
        # matches but person A disappears and returns with the same ID.
        streams = {"base": ("AB", "AC", "A"), "candidate": ("AB", "B", "AB")}
        names = ["first", "second"]
        with TemporaryDirectory() as tmp:
            root, output = Path(tmp) / "train", Path(tmp) / "predictions"
            for name in names:
                seq = root / name
                (seq / "gt").mkdir(parents=True)
                (seq / "seqinfo.ini").write_text("[Sequence]\nseqLength=3\n")
                (seq / "gt" / "gt.txt").write_text("".join(
                    f"{frame},{person},{30 * person},10,10,10,1,1,1\n"
                    for frame in (1, 2, 3) for person in (1, 2)
                ))
                for method, frames in streams.items():
                    data = output / method / "data"
                    data.mkdir(parents=True, exist_ok=True)
                    (data / f"{name}.txt").write_text("".join(
                        f"{frame},{identity},{30 * identity},10,10,10,1,-1,-1,-1\n"
                        for frame, present in enumerate(frames, 1)
                        for identity, key in enumerate("ABC", 1) if key in present
                    ))

            scores = evaluate(root, output, names, list(streams), include_tp=True, include_frag=True)
            expected = evaluate(root, output, names, list(streams), include_tp=True)
            for method in streams:
                for name, row in expected[method].items():
                    gaps = (2 if name == "COMBINED_SEQ" else 1) if method == "candidate" else 0
                    self.assertEqual(scores[method][name], dict(row, Frag=gaps))

            old, new = (scores[m]["first"] for m in streams)
            self.assertEqual((old["IDSW"], new["IDSW"]), (0, 0))
            self.assertLess(new["FP"], old["FP"])
            for metric in ("TP", "HOTA", "IDF1", "AssA"):
                self.assertGreater(new[metric], old[metric])
