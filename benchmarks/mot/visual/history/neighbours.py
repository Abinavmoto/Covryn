"""Exploratory check after viewing the four holdout results. No fresh test here."""

import argparse
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ...run import write_frame
from ...trials.streams import frames
from ..returning.score import audit, measure
from .replay import OUT, load, specs
from .score import verify


def keep(rows):
    """Check if two older, stronger neighbours explain a weak strip between them."""
    decision = np.ones(len(rows), dtype=bool)
    boxes = rows[:, 2:6]
    sizes = boxes[:, 2:] - boxes[:, :2]
    cx = (boxes[:, 2] + boxes[:, 0]) / 2
    for i in np.flatnonzero(rows[:, 7] <= .50):
        w, h = sizes[i]
        x1, y1, x2, y2 = boxes[i]
        aligned = (np.abs(boxes[:, 1] - y1) < .15 * h) & (np.abs(boxes[:, 3] - y2) < .15 * h)
        peers = aligned & (rows[:, 7] > .50) & (rows[:, 12] > rows[i, 12]) & (sizes[:, 0] > w)
        left = boxes[peers & (cx < x1), 2]
        right = boxes[peers & (cx > x2), 0]
        if len(left) and len(right):
            # Require support from both sides, allowing a central strip as wide
            # as one quarter of this box. Do not count overlapping areas twice.
            if left.max() >= x1 + .2 * w and right.min() <= x2 - .2 * w and right.min() - left.max() <= .25 * w:
                decision[i] = False
    return decision


def experiment(split, out, cache, root):
    source = out / split
    names, lock = verify(split, source, root, cache)
    scores, original = measure("merged", root=root, target=source, names=names, group="dance_new")
    with TemporaryDirectory() as directory:
        target = Path(directory)
        folder = target / "neighbours/data"
        folder.mkdir(parents=True)
        for name, spec in specs(split).items():
            buffer = StringIO()
            data = load(cache, name)
            for t, rows in enumerate(frames(data["rows"], spec["frames"]), 1):
                write_frame(buffer, t, ((*r[2:6], r[1]) for r in rows[keep(rows)]))
            (folder / (name + ".txt")).write_bytes(buffer.getvalue().encode("ascii"))
        result, updated = measure("neighbours", root=root, target=target, names=names, group="dance_new")
    return dict(post_hoc=True, split=split, manifest_sha256=lock, source=scores, neighbours=result,
                paired=audit(original, updated, names))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    results = experiment(args.split, args.out, args.cache or args.out / args.split, args.root)
    path = args.out / (args.split + "-neighbours.json")
    path.write_bytes((json.dumps(results, indent=2, allow_nan=False) + "\n").encode("ascii"))
