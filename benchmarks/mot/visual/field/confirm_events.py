"""Check existing crossing events against a second tracker without editing a track."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...trials.streams import frames
from ..compare import POOLED
from ..holdout.inputs import check
from .diagnose import endpoints
from .events import _crossings, _match
from .linezone import field_alerts
from .replay import HERE, OUT, specs
from .reuse import pairs
from .score import verify


def read(path, count):
    values = np.loadtxt(path, delimiter=",", ndmin=2)
    values[:, 2:4] -= 1
    values[:, 4:6] += values[:, 2:4]
    return frames(values, count)


def support(original, control, events, count):
    """Both observations need a spatial match to the same supporting track.

    The replay loads whole files for convenience. Only the two event endpoints
    are queried for a decision and neither can use a later observation.
    """
    matched = {}
    for t, (a, b) in enumerate(zip(read(original, count), read(control, count), strict=True), 1):
        if np.any(a[:, 0] != t) or np.any(b[:, 0] != t):
            raise ValueError("Expected chronological reports")
        left, right = pairs(a[:, 2:6], b[:, 2:6])
        matched.update({(t, a[i, 1]): b[j, 1] for i, j in zip(left, right, strict=True)})
    return np.array([a in matched and matched[a] == matched.get(b) for a, b in events], dtype=bool)


def compare_events(root, target, controls, n, spec, saved, method):
    w, h, fps = spec["width"], spec["height"], spec["fps"]
    src = target / "merged/data" / (n + ".txt")
    ref = controls / method / "data" / (n + ".txt")
    check(ref, saved["outputs"][n][method])
    reports = _crossings(src, w, h, fps)
    events = endpoints(src, w, fps, False)
    accepted = support(src, ref, events, spec["frames"])
    truth = _crossings(root / n / "gt/gt.txt", w, h, fps, labels=True)
    rows = np.loadtxt(src, delimiter=",", ndmin=2)
    alerts = field_alerts(src, rows, reports, w, h, fps)
    result = {}
    for key, data in (("events", reports), ("alerts", alerts)):
        counts = _match(truth, data[accepted])
        counts["sent_to_review"] = int((~accepted).sum())
        result[key] = counts
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    target = args.out / "holdout"
    names, lock = verify("holdout", target, args.root, args.cache or target)
    controls = json.loads((HERE / "results/controls.json").read_bytes())
    if controls["manifest_sha256"] != lock:
        raise ValueError("Wrong baseline manifest")
    info = specs("holdout")
    results = {"events": {}, "alerts": {}}
    for method in ("bytetrack", "ocsort", "ocsort_byte"):
        records = {n: compare_events(args.root, target, args.out / "controls", n, info[n],
                                     controls, method) for n in names}
        for key, methods in results.items():
            values = {n: r[key] for n, r in records.items()}
            totals = Counter()
            for row in values.values():
                totals.update(row)
            values[POOLED] = totals
            methods[method] = values
    print(json.dumps(dict(post_hoc=True, manifest_sha256=lock, **results), indent=2))
