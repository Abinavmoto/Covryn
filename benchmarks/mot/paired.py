"""Check box quality with original CLEAR matches held fixed, including regressions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dense import check_inputs
from .refinement import GROUPS
from .run import file_hash


def overlap(a, b):
    """IoU of corresponding pairs in MOT left, top, width, height coordinates."""
    end = np.minimum(a[:, :2] + a[:, 2:], b[:, :2] + b[:, 2:])
    intersection = np.maximum(0, end - np.maximum(a[:, :2], b[:, :2])).prod(axis=1)
    return intersection / (a[:, 2:].prod(axis=1) + b[:, 2:].prod(axis=1) - intersection)


def match(similarity, gt, ids, previous):
    # Follow TrackEval CLEAR 1.3.0 at IoU .5, including its treatment of
    # empty frames. Scores for publication still come from TrackEval itself.
    if not len(gt) or not len(ids):
        return np.array([], dtype=int), np.array([], dtype=int)
    score = similarity + 1000 * (previous[gt, None] == ids)
    score[similarity < .5 - np.finfo(float).eps] = 0
    rows, cols = linear_sum_assignment(-score)
    valid = score[rows, cols] > 0
    rows, cols = rows[valid], cols[valid]
    previous.fill(-1)
    previous[gt[rows]] = ids[cols]
    return rows, cols


def paired(dataset, profile, name, path, expected):
    raw = dataset.get_raw_seq_data(profile, name)
    online = dataset.get_preprocessed_seq_data(raw, "pedestrian")
    after = np.loadtxt(path, delimiter=",", usecols=range(6), ndmin=2)
    previous = np.full(online["num_gt_ids"], -1)
    last = previous.copy()
    offset = switches = 0
    pairs = []
    for t, sim in enumerate(online["similarity_scores"]):
        source = raw["tracker_dets"][t]
        target = after[offset:offset + len(source)]
        offset += len(source)
        if not (np.all(target[:, 0] == t + 1) and np.array_equal(target[:, 1], raw["tracker_ids"][t])):
            raise ValueError(f"Frame or identity changed in {name} at {t + 1}")
        gt, ids = online["gt_ids"][t], online["tracker_ids"][t]
        rows, cols = match(sim, gt, ids, previous)
        if not len(rows):
            continue
        old_ids = last[gt[rows]]
        switches += int(np.count_nonzero((old_ids >= 0) & (old_ids != ids[cols])))
        last[gt[rows]] = ids[cols]
        # TrackEval removes distractors and renumbers IDs. Recover original
        # row indices by exact coordinates only when this mapping is unique.
        if len(ids) != len(source):
            indices = {tuple(box): i for i, box in enumerate(source)}
            if len(indices) != len(source):
                raise ValueError(f"Ambiguous original rows in {name} at {t + 1}")
            original = [indices[tuple(box)] for box in online["tracker_dets"][t][cols]]
        else:
            original = cols
        gt_boxes = online["gt_dets"][t][rows]
        pairs.append(np.column_stack((sim[rows, cols], overlap(gt_boxes, target[original, 2:]))))
    values = np.concatenate(pairs)
    counts = (len(values), online["num_tracker_dets"] - len(values), switches)
    if offset != len(after) or counts != tuple(expected[key] for key in ("TP", "FP", "IDSW")):
        raise ValueError(f"Original CLEAR counts or emission count changed for {name}")
    return values


def summary(values):
    return dict(pairs=len(values), mean_iou=values.mean(axis=0).tolist(),
                at_least_075=(values >= .75).sum(axis=0).tolist(),
                at_least_090=(values >= .90).sum(axis=0).tolist(),
                refined_below_050=int(np.count_nonzero(values[:, 1] < .5)))


def main():
    from trackeval.datasets import MotChallenge2DBox

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/refinement"))
    args = parser.parse_args()
    archive, profile, names = GROUPS[args.group]
    baseline = json.loads(Path(__file__).with_name(archive).read_bytes())
    runs = json.loads((args.output / f"{args.group}_results.json").read_bytes())
    root, benchmark = (args.mot20, "MOT20") if args.group == "dense" else (args.data, "MOT17")
    check_inputs(root, baseline["sequences"], names)
    dataset = MotChallenge2DBox({
        "BENCHMARK": benchmark, "SPLIT_TO_EVAL": "train", "SKIP_SPLIT_FOL": True,
        "GT_FOLDER": str(root), "TRACKERS_FOLDER": str(args.output), "TRACKERS_TO_EVAL": [profile],
        "SEQ_INFO": dict.fromkeys(names), "DO_PREPROC": True, "PRINT_CONFIG": False,
    })
    results = {}
    for name in names:
        original = args.output / profile / "data" / f"{name}.txt"
        target = args.output / "refined" / "data" / f"{name}.txt"
        if (file_hash(original) != baseline["sequences"][name]["output_sha256"][profile]
                or file_hash(target) != runs["sequences"][name]["output_sha256"]["refined"]):
            raise ValueError(f"Trajectory hash changed for {name}")
        results[name] = paired(dataset, profile, name, target, baseline["scores"][profile][name])
    results["COMBINED_SEQ"] = np.concatenate(list(results.values()))
    report = {name: summary(values) for name, values in results.items()}
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
