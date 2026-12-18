"""Attribute MOT15 errors to shared detections, unique reports, and forecasts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...baselines import _load
from ...dense import check_inputs
from ...trials.paired import trace
from .inputs import CACHE, ROOT, SCENES, check, detections, digest
from .policy import PRIMARY
from .score import LOCK


def key(t, box):
    return int(t), *np.round(box, 5)


def reasons(path, spec, control):
    """Recover the pinned OC-SORT emission decision without changing its code."""
    oc = _load("ocsort").OCSort(det_thresh=.5, use_byte=False)
    dims = spec["height"], spec["width"]
    raw = set()
    why = {}
    for t, det in enumerate(detections(path, spec["frames"]), 1):
        frame = oc.update(det.copy(), dims, dims)
        np.testing.assert_array_equal(frame, control[control[:, 0] == t, 1:])
        for row in det:
            source = key(t, row[:4])
            if source in raw:
                raise ValueError("Nonunique source detection")
            raw.add(source)
            if row[4] <= .5:
                why[source] = "low_score"
        for track in oc.trackers:
            if track.time_since_update:
                continue
            last = track.last_observation
            source = key(t, last[:4] if last.sum() >= 0 else track.get_state()[0])
            if source in why or source not in raw:
                raise ValueError("Ambiguous OC-SORT source box")
            if track.hit_streak >= oc.min_hits or t <= oc.min_hits:
                why[source] = "reported"
            elif track.hit_streak == 0 or track.age == track.hit_streak:
                why[source] = "initial"
            else:
                why[source] = "resumed"
    if why.keys() != raw:
        raise ValueError("Unmapped source rows")
    return why


def partition(root, out):
    folder = out / "mot15"
    manifest = folder / "manifest.json"
    check(manifest, LOCK["mot15"])
    check_inputs(root, SCENES, list(SCENES))
    records = json.loads(manifest.read_bytes())["sequences"]
    counts = Counter()
    risks = []
    for name, spec in SCENES.items():
        with np.load(out / (name + ".npz"), allow_pickle=False) as data:
            arrays = dict(data)
        if digest(arrays) != spec["arrays_sha256"]:
            raise ValueError("Changed inputs")
        rows, oc = arrays["rows"], arrays["ocsort"]
        pool = reasons(root / name / "det/det.txt", spec, oc)
        counts["detections"] += len(pool)
        counts["observations"] += len(rows)
        counts["below_half"] += int((rows[:, 7] < .5).sum())
        risks.extend(arrays["risk"])
        observed = {tuple(row[:2]): key(row[0], row[8:12]) for row in rows}
        sources = {}
        for method in ("merged", PRIMARY, "ocsort"):
            path = folder / method / "data" / (name + ".txt")
            check(path, records[name]["stats"][method]["output_sha256"])
            ids = np.loadtxt(path, delimiter=",", usecols=(0, 1), ndmin=2)
            status = trace(root, folder, name, method, "MOT15").status
            if len(ids) != len(status) or np.any(status < 0):
                raise ValueError("Expected one TP/FP outcome per MOT15 row")
            if method == "merged":
                np.testing.assert_array_equal(ids, rows[:, :2])
                counts["merged_FP"] += int((status == 0).sum())
                queried = np.isfinite(arrays["zoom"][:, 0])
                counts["queried_FP"] += int(((status == 0) & queried).sum())
                continue
            if method == "ocsort":
                np.testing.assert_array_equal(ids, oc[:, [0, 5]])
                # Pinned OC-SORT returns the source measurement when observed.
                src = [key(row[0], row[1:5]) for row in oc]
            else:
                predictions = set(records[name]["positions"][method])
                src = [None if i in predictions else observed[tuple(pair)] for i, pair in enumerate(ids)]
            matched = {}
            for k, hit in zip(src, status, strict=True):
                if k is None:
                    counts["forecast_TP" if hit else "forecast_FP"] += 1
                elif k in matched or k not in pool:
                    raise ValueError("Cannot uniquely identify reported detector row")
                else:
                    matched[k] = hit
            sources[method] = matched
            _, inv, sizes = np.unique(ids[:, 1], return_inverse=True, return_counts=True)
            counts[method + "_FP_ten_or_more_reports"] += int(((sizes[inv] >= 10) & (status == 0)).sum())
        if sources["ocsort"].keys() != {k for k, v in pool.items() if v == "reported"}:
            raise ValueError("OC-SORT decisions differ from archived reports")
        for k in sources[PRIMARY].keys() - sources["ocsort"].keys():
            counts["oc_withheld_" + pool[k] + ("_TP" if sources[PRIMARY][k] else "_FP")] += 1
        shared = sources[PRIMARY].keys() & sources["ocsort"].keys()
        for method, hits in sources.items():
            for k, hit in hits.items():
                group = "shared" if k in shared else "unique"
                counts[f"{method}_{group}_" + ("TP" if hit else "FP")] += 1
    return dict(sorted(counts.items()), mean_risk=float(np.mean(risks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    result = partition(args.root, args.out)
    (args.out / "partition.json").write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
