"""Offline checks for archive alignment, causal replay and tampered reports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import replay, score
from .policy import METHODS
from .test_policy import frame


class ReplayTests(unittest.TestCase):
    def test_cold_start_checks_both_evidence_and_every_report(self):
        blocks = [frame(t) for t in range(1, replay.PREFIX + 3)]
        fields = ("rows", "risk", "zoom", "other", "features")
        full = {key: np.concatenate(parts) for key, parts in zip(fields, zip(*blocks), strict=True)}
        full["det"] = np.empty((0, 6))
        full["ocsort"] = np.empty((0, 6))
        info = dict(frames=len(blocks), width=640, height=480, fps=20)
        outputs = replay.emit(full, info)
        short = replay.prefix(full, replay.PREFIX)
        replay.check_prefix(short, full, info, outputs)
        altered = dict(short, risk=short["risk"] + .01)
        with self.assertRaisesRegex(ValueError, "evidence"):
            replay.check_prefix(altered, full, info, outputs)
        # Replace a real stream with a spurious frame before the cut.
        with self.assertRaisesRegex(ValueError, "ocsort"):
            replay.check_prefix(short, full, info, dict(outputs, ocsort=b"1,2,3\n"))

    def test_trajectory_tamper_fails_before_opening_any_labels(self):
        with TemporaryDirectory() as folder, patch.object(score, "HERE", Path(folder)):
            root = Path(folder)
            records = {}
            for name, spec in score.specs("holdout").items():
                hashes = {}
                for method in METHODS:
                    path = root / method / "data" / (name + ".txt")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"")
                    hashes[method] = score.file_hash(path)
                records[name] = dict(outputs=hashes, prefix_frames=replay.PREFIX, frames=spec["frames"])
            specs = json.dumps(score.specs("holdout"), sort_keys=True).encode()
            manifest = dict(split="holdout", sequences=records, primary=replay.PRIMARY,
                            specs=score.sha256(specs).hexdigest())
            for filename in ("manifest.json", "frozen.json"):
                (root / filename).write_text(json.dumps(manifest), encoding="ascii")
            path.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "Unexpected input"):
                score.verify("holdout", root, root / "missing_labels")
