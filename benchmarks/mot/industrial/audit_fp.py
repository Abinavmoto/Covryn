"""After scoring, locate false truck reports using the original equipment polygons."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np

from ..run import file_hash
from ..visual.returning.score import measure
from .prepare_earth import ANNOTATIONS, COUNT
from .replay import HERE, OUT
from .score import verify


def objects(xml):
    labels = defaultdict(list)
    for obj in ET.fromstring(xml).findall("object"):
        for polygon in obj.findall("polygon"):
            t = int(polygon.findtext("t")) + 1
            if 1 <= t <= COUNT:
                x, y = zip(*[(int(v.findtext("x")), int(v.findtext("y")))
                             for v in polygon.findall("pt")], strict=True)
                labels[t, obj.findtext("name")].append((min(x), min(y), max(x), max(y)))
    return labels


def iou(box, other):
    x, y, r, b = box
    a, c, d, e = other
    shared = max(0, min(r, d) - max(a, x)) * max(0, min(b, e) - max(c, y))
    return shared / ((r - x) * (b - y) + (d - a) * (e - c) - shared)


def summarize(rows):
    categories, ratios = Counter(), []
    for identity, truck, excavator, ratio in rows.values():
        if truck >= .50:
            categories["overlaps_truck"] += 1
        elif excavator >= .50:
            categories["overlaps_excavator"] += 1
        elif truck >= .30:
            categories["partial_truck"] += 1
            ratios.append(ratio)
        else:
            categories["other"] += 1
    return dict(total=len(rows), categories=dict(categories),
                partial_width_ratio_median=float(np.median(ratios)) if ratios else None)


def audit(path):
    verify(OUT)
    if file_hash(path) != ANNOTATIONS:
        raise ValueError("Different source annotations")
    names = ("earth104154", "earth152129")
    root = OUT / "labels"
    specs = json.loads((HERE / "earth.json").read_bytes())["sequences"]
    for name in names:
        if file_hash(root / name / "gt/gt.txt") != specs[name]["labels_sha256"]:
            raise ValueError("Unexpected truck labels")
    runs = {}
    for key in ("covryn", "combined"):
        scores, traces = measure(key, root=root, target=OUT, group="industrial", names=names)
        for name in names:
            with ZipFile(path) as archive:
                labels = objects(archive.read("DetectionTrackingAnnotations/" + name[5:] + ".xml"))
            rows = np.loadtxt(OUT / key / "data" / (name + ".txt"), delimiter=",", ndmin=2)
            fp = {}
            for row, status in zip(rows, traces[name].status, strict=True):
                if status != 0:
                    continue
                t, ident = map(int, row[:2])
                x, y, w, h = row[2:6]
                box = (x - 1, y - 1, x - 1 + w, y - 1 + h)
                trucks = labels[t, "truck"]
                if len(trucks) > 1 or t in fp:
                    raise ValueError("This analysis assumes one truck and at most one FP per frame")
                ratio = w / (trucks[0][2] - trucks[0][0]) if trucks else None
                exc = max((iou(box, b) for b in labels[t, "excavator"]), default=0.)
                fp[t] = (ident, iou(box, trucks[0]) if trucks else 0., exc, ratio)
            if len(fp) != scores[name]["FP"]:
                raise ValueError("CLEAR counts differ")
            runs[key, name] = fp
    result = {}
    for name in names:
        old, new = runs["covryn", name], runs["combined", name]
        added = {t: row for t, row in new.items() if t not in old}
        result[name] = dict(covryn=summarize(old), combined=summarize(new),
                            added=summarize(added), removed_frames=sorted(old.keys() - new.keys()),
                            added_by_id=dict(Counter(v[0] for v in added.values())))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    report = audit(parser.parse_args().annotations)
    (OUT / "errors.json").write_text(json.dumps(report, indent=2) + "\n")
