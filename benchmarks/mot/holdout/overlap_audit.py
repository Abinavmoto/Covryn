"""Explain unmatched truck reports after scoring. No labels enter the tracker."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from benchmarks.mot.industrial.audit_fp import iou, objects
from benchmarks.mot.trials.paired import trace
from run_holdout import NAMES, dump, file_hash, source, verify


def audit(data, out):
    verify(out)
    results = json.loads((out / "results.json").read_bytes())
    annotations = data / "DetectionTrackingAnnotations.zip"
    if file_hash(annotations) != source.ANNOTATIONS:
        raise ValueError("Unexpected annotation file")
    folder = out / "labels"
    total = Counter()
    clips = {}
    with ZipFile(annotations) as archive:
        for name in NAMES:
            xml = archive.read(f"DetectionTrackingAnnotations/{name[5:]}.xml")
            if source.truck_labels(xml) != (folder / name / "gt" / "gt.txt").read_bytes():
                raise ValueError("Truck labels differ from source")
            labels = objects(xml)
            run = trace(folder, out, name, "combined", "MOT17")
            rows = np.loadtxt(out / "combined" / "data" / (name + ".txt"),
                              delimiter=",", ndmin=2)
            if (np.diff(rows[:, 0]) < 0).any():
                raise ValueError("Expected predictions in frame order")
            counts = Counter()
            for row, status in zip(rows, run.status, strict=True):
                if status != 0:
                    continue
                t = int(row[0])
                x, y, w, h = row[2:6]
                box = (x - 1, y - 1, x - 1 + w, y - 1 + h)
                trucks = labels[t, "truck"]
                excavators = labels[t, "excavator"]
                truck = max((iou(box, b) for b in trucks), default=0.)
                excavator = max((iou(box, b) for b in excavators), default=0.)
                # Count each false report once, in priority order.
                if truck >= .50:
                    counts["truck_at_least_50"] += 1
                elif excavator >= .50:
                    counts["excavator_at_least_50"] += 1
                elif truck >= .30:
                    counts["truck_30_to_under_50"] += 1
                else:
                    counts["other"] += 1
            if sum(counts.values()) != results["scores"]["combined"][name]["FP"]:
                raise ValueError("Unmatched count differs from the scored result")
            clips[name] = dict(counts)
            total.update(counts)
    return dict(post_hoc=True, method="combined", clips=clips, total=dict(total))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/Data"))
    parser.add_argument("--out", type=Path, default=Path("benchmark-output/holdout"))
    args = parser.parse_args()
    dump(args.out / "overlap.json", audit(args.data, args.out))
