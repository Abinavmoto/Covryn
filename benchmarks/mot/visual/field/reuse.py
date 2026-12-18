"""Exploratory checks after scoring. Optional dependency on supervision 0.34.1."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ...run import file_hash, write_frame
from ...trials.streams import frames
from ..holdout.inputs import check
from ..movement.capacity import overlaps
from .controls import LOCK, measure
from .replay import HERE, OUT, load, specs
from .score import verify

METHODS = ("supervision_smoother", "median", "median_latched",
           "byte_agreement", "byte_for_weak", "byte_blend")


def pairs(source, byte):
    """One-to-one matches within a single frame. Never equate IDs across trackers."""
    iou = overlaps(source, byte)
    # Maximum eligible pair count, then maximum summed overlap.
    cost = np.where(iou >= .5, -1 - min(iou.shape) - iou, 0.)
    left, right = linear_sum_assignment(cost)
    valid = iou[left, right] >= .5
    return left[valid], right[valid]


class Comparisons:
    def __init__(self):
        import supervision as sv
        if sv.__version__ != "0.34.1":
            raise ValueError("Expected supervision 0.34.1")
        self.sv = sv
        self.smoother = sv.DetectionsSmoother(length=5)
        self.last = {}
        self.admitted = set()

    def update(self, rows, byte):
        source = rows[:, 2:6]
        ids = rows[:, 1].astype(np.int64)
        reports = np.column_stack((source, ids))
        # Frigate-inspired score history. Use our own fixed three-frame window.
        self.last = {k: (*self.last.get(k, (0., 0.))[-2:], q)
                     for k, q in zip(ids, rows[:, 7], strict=True)}
        high = {k for k, scores in self.last.items() if sorted(scores)[1] > .5}
        self.admitted = (self.admitted & set(ids)) | high
        # Check whether the second tracker sees a person here on this same frame.
        left, right = pairs(source, byte)
        agree = np.zeros(len(rows), dtype=bool)
        agree[left] = True
        blend = reports.copy()
        blend[left, :4] = (source[left] + byte[right]) * .5
        det = self.sv.Detections(xyxy=source.copy(), tracker_id=ids)
        smoothed = self.smoother.update_with_detections(det)
        if len(smoothed) != len(rows) or (len(rows) and not np.array_equal(smoothed.tracker_id, ids)):
            raise ValueError("Smoother changed active identities")
        return dict(supervision_smoother=np.column_stack((smoothed.xyxy, ids)),
                    median=reports[[k in high for k in ids]],
                    median_latched=reports[[k in self.admitted for k in ids]],
                    byte_agreement=reports[agree], byte_for_weak=reports[agree | (rows[:, 7] > .5)],
                    byte_blend=blend)


def replay(name, *, cache, root_out, references, length):
    from contextlib import ExitStack
    byte_path = root_out / "controls/bytetrack/data" / (name + ".txt")
    check(byte_path, references["outputs"][name]["bytetrack"])
    other = np.loadtxt(byte_path, delimiter=",", ndmin=2)
    other[:, 2:4] -= 1
    other[:, 4:6] += other[:, 2:4]
    rows = load(cache, name)["rows"]
    state = Comparisons()
    paths = {k: root_out / "reuse" / k / "data" / (name + ".txt") for k in METHODS}
    with ExitStack() as stack:
        writers = {}
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            writers[key] = stack.enter_context(path.open("w", encoding="ascii", newline=""))
        batches = zip(frames(rows, length[name]), frames(other, length[name]), strict=True)
        for t, (observed, byte) in enumerate(batches, 1):
            if np.any(observed[:, 0] != t) or np.any(byte[:, 0] != t):
                raise ValueError("Out-of-order inputs")
            for key, reports in state.update(observed, byte[:, 2:6]).items():
                write_frame(writers[key], t, reports)
    return {key: file_hash(path) for key, path in paths.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    folder = args.out / "holdout"
    cache = args.cache or folder
    names, lock = verify("holdout", folder, args.root, cache)
    ref = json.loads((HERE / "results/controls.json").read_bytes())
    if lock != LOCK or ref["manifest_sha256"] != lock:
        raise ValueError("Wrong baseline manifest")
    info = specs("holdout")
    job = partial(replay, cache=cache, root_out=args.out, references=ref,
                  length={k: v["frames"] for k, v in info.items()})
    score = partial(measure, info=info, target=args.out / "reuse", root=args.root)
    with ProcessPoolExecutor(args.workers) as pool:
        outputs = dict(zip(names, pool.map(job, names), strict=True))
        results = dict(zip(METHODS, pool.map(score, METHODS), strict=True))
    report = dict(post_hoc=True, manifest_sha256=lock, supervision="0.34.1", outputs=outputs)
    for metric in ("scores", "events", "gaps"):
        report[metric] = {key: results[key][metric] for key in METHODS}
    (args.out / "reuse/results.json").write_bytes((json.dumps(report, indent=2) + "\n").encode("ascii"))
