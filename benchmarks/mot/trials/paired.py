"""Paired CLEAR diagnostics. Labels are used only after trajectories are frozen."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

EPS = np.finfo(float).eps


@dataclass
class Trace:
    # One entry per evaluated person-frame, in TrackEval's ground-truth order.
    keys: np.ndarray
    tracker: np.ndarray
    fragments: np.ndarray
    switches: np.ndarray
    status: np.ndarray  # Original prediction order: hit 1, FP 0, distractor -1.
    counts: dict


def _retained(raw, data, t, benchmark):
    """Recover source row numbers for the pinned pedestrian preprocessing.

    TrackEval compacts track IDs independently per run. Only frames that lost
    rows need a second assignment to locate the removed distractors.
    """
    keep = np.ones(len(raw["tracker_ids"][t]), dtype=bool)
    if len(keep) != len(data["tracker_ids"][t]):
        if benchmark == "KITTI":
            # TrackEval can remove both matched and unmatched rows. The
            # remaining boxes preserve their source coordinates and order.
            boxes = raw["tracker_dets"][t]
            if len(np.unique(boxes, axis=0)) != len(boxes):
                raise ValueError("Ambiguous KITTI source row")
            retained = set(map(tuple, data["tracker_dets"][t]))
            keep = np.array([tuple(b) in retained for b in boxes], dtype=bool)
            if not np.array_equal(boxes[keep], data["tracker_dets"][t]):
                raise ValueError("KITTI source alignment changed")
            return keep
        scores = raw["similarity_scores"][t].copy()
        scores[scores < 0.5 - EPS] = 0
        g, p = linear_sum_assignment(-scores)
        ignored = [2, 7, 8, 12] + ([6] if benchmark == "MOT20" else [])
        removed = np.isin(raw["gt_classes"][t][g], ignored) & (scores[g, p] > EPS)
        keep[p[removed]] = False
        if not np.array_equal(raw["tracker_dets"][t][keep], data["tracker_dets"][t]):
            raise ValueError("Distractor mask differs from TrackEval")
    return keep


def trace(root: Path, output: Path, name: str, method: str, benchmark: str) -> Trace:
    """Reconstruct one CLEAR assignment and verify against TrackEval itself."""
    from trackeval.datasets import MotChallenge2DBox

    if benchmark not in ("MOT15", "MOT17", "MOT20"):
        raise ValueError("Expected MOT15, MOT17 or MOT20")
    ds = MotChallenge2DBox({
        "BENCHMARK": benchmark, "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
        "GT_FOLDER": str(root), "TRACKERS_FOLDER": str(output), "TRACKERS_TO_EVAL": [method],
        "SEQ_INFO": {name: None}, "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    raw = ds.get_raw_seq_data(method, name)
    data = ds.get_preprocessed_seq_data(raw, "pedestrian")
    return assignment(raw, data, benchmark, name, method)


def assignment(raw, data, benchmark, name, method):
    """Match the pinned CLEAR score using TrackEval's own preprocessed rows."""
    from trackeval.metrics import CLEAR

    metric = CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False})
    expected = metric.eval_sequence(data)
    n = data["num_gt_dets"]
    keys = np.empty((n, 2), dtype=np.int64)
    tracker = np.full(n, -1, dtype=np.int64)
    fragments = np.zeros(n, dtype=bool)
    switches = np.zeros(n, dtype=bool)
    status = np.full(sum(map(len, raw["tracker_ids"])), -1, dtype=np.int8)
    previous = np.full(data["num_gt_ids"], -1, dtype=np.int64)
    last = previous.copy()
    start = offset = 0
    for t, (gt, pred) in enumerate(zip(data["gt_ids"], data["tracker_ids"])):
        index = slice(start, start + len(gt))
        start += len(gt)
        if benchmark == "KITTI":
            # The native evaluator filters occlusion, truncation and DontCare.
            # Its compact GT IDs are stable across methods. Use them only after
            # confirming identical keys between both evaluations.
            people = None
        else:
            people = raw["gt_extras"][t]["zero_marked"] != 0
            # MOT15 column eight is a world coordinate, not a class label.
            if benchmark != "MOT15":
                people &= raw["gt_classes"][t] == 1
        keys[index, 0] = t + 1
        keys[index, 1] = gt if people is None else raw["gt_ids"][t][people]
        keep = _retained(raw, data, t, benchmark)
        src = np.flatnonzero(keep)
        rows = status[offset:offset + len(keep)]
        offset += len(keep)
        rows[src] = 0
        if not len(gt) or not len(pred):
            continue  # The pinned CLEAR implementation also skips state updates.
        overlap = data["similarity_scores"][t]
        weights = 1000 * (previous[gt, None] == pred) + overlap
        weights[overlap < metric.threshold - EPS] = 0
        g, p = linear_sum_assignment(-weights)
        valid = weights[g, p] > EPS
        g, p = g[valid], p[valid]
        people, labels = gt[g], pred[p]
        rows[src[p]] = 1
        tracker[index][g] = raw["tracker_ids"][t][src[p]]
        seen = last[people] >= 0
        fragments[index][g] = seen & (previous[people] < 0)
        switches[index][g] = seen & (last[people] != labels)
        previous.fill(-1)
        previous[people] = last[people] = labels
    counts = dict(TP=int((tracker >= 0).sum()), FP=int((status == 0).sum()),
                  FN=int((tracker < 0).sum()), IDSW=int(switches.sum()), Frag=int(fragments.sum()))
    for field, value in counts.items():
        key = "CLR_" + field if field in ("TP", "FP", "FN") else field
        if expected[key] != value:
            raise ValueError(f"CLEAR mismatch on {name} {method} {field}")
    return Trace(keys, tracker, fragments, switches, status, counts)


def changes(old: Trace, new: Trace, *, same_tracker: bool) -> dict[str, int]:
    """Partition separate matched person-frames and check hidden interruptions.

    Use same_tracker=True only for output variants sharing an ID generator.
    Numeric ID equality has no meaning across independent trackers. Count
    sequence-local people separately before pooling these counts by addition.
    """
    if not np.array_equal(old.keys, new.keys):
        raise ValueError("The two runs must share identical evaluated person-frames")
    before, after = old.tracker >= 0, new.tracker >= 0
    both = before & after
    lost, gained = before & ~after, after & ~before
    people, person = np.unique(old.keys[:, 1], return_inverse=True)
    result = {
        "gained": int(gained.sum()),
        "lost": int(lost.sum()),
        "retained": int(both.sum()),
        "people_with_any_loss": int(np.unique(person[lost]).size),
    }
    if same_tracker:
        changed = both & (old.tracker != new.tracker)
        result["same_id"] = int(both.sum() - changed.sum())
        result["changed_id"] = int(changed.sum())

    # A break can shift one frame without increasing interruptions for that
    # person. Compare each person's event counts as well as exact positions.
    for key, a, b in (("TP", before, after), ("Frag", old.fragments, new.fragments),
                      ("IDSW", old.switches, new.switches)):
        count = len(people)
        delta = np.bincount(person[b], minlength=count) - np.bincount(person[a], minlength=count)
        result[f"people_worse_{key}"] = int((delta < 0 if key == "TP" else delta > 0).sum())
        if key != "TP":
            result[f"added_{key}"] = int((b & ~a).sum())
            result[f"removed_{key}"] = int((a & ~b).sum())
    return result
