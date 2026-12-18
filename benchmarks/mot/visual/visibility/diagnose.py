"""After scoring, isolate changes to horizontal and vertical box edges."""

import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..returning.score import audit, measure
from .replay import OUT
from .score import verify


def separate(before, after):
    """Swap stored MOT columns without recomputing or rounding coordinates."""
    horizontal, vertical = [], []
    for old, new in zip(before.splitlines(), after.splitlines(), strict=True):
        a, b = old.split(","), new.split(",")
        if (len(a) != 10 or len(b) != 10 or a[:2] != b[:2]
                or a[3] != b[3] or a[6:] != b[6:]):
            raise ValueError("Only left, width and height may change")
        horizontal.append(",".join(b[:5] + a[5:]))
        vertical.append(",".join(a[:5] + b[5:]))
    return horizontal, vertical


def limits(reports, labelled, matched):
    """A box can match at most one person, and only in its own frame."""
    available, people, current = map(Counter, (reports, labelled, matched))
    shortages = current - available
    return dict(max_matches=sum((available & people).values()),
                frames_below_source=len(shortages), min_lost=sum(shortages.values()))


def diagnose(split, out, root):
    source = out / split
    names, lock = verify(split, source, root)
    axes = ("horizontal", "vertical")
    _, merged = measure("merged", root=root, target=source, group="dance_new", names=names)
    counts, bounds = {}, {}
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        for axis in axes:
            (temp / axis / "data").mkdir(parents=True)
        for name in names:
            path = Path("data") / (name + ".txt")
            rows = separate((source / "retention" / path).read_text(),
                            (source / "continuity" / path).read_text())
            counts[name] = len(rows[0])
            times = merged[name].keys[:, 0]
            bounds[name] = limits((int(row.split(",", 1)[0]) for row in rows[0]),
                                  times, times[merged[name].tracker >= 0])
            for axis, stream in zip(axes, rows, strict=True):
                (temp / axis / path).write_text("".join(row + "\n" for row in stream))
        scores, paired = {}, {}
        for key in ("retention", *axes, "continuity"):
            target = temp if key in axes else source
            scores[key], run = measure(key, root=root, target=target,
                                       group="dance_new", names=names)
            if key == "retention":
                reference = run
            else:
                paired[key] = audit(reference, run, names)
    return dict(post_hoc=True, split=split, manifest_sha256=lock, reports=counts,
                frame_limits=bounds, scores=scores, paired_vs_retention=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    args = parser.parse_args()
    result = diagnose(args.split, args.out, args.root)
    path = args.out / (args.split + "-axes.json")
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
