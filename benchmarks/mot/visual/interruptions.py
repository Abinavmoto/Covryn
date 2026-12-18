"""Retrospective diagnosis of lost person-frames, never an input to inference."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..run import SEQUENCES, file_hash
from ..trials.paired import changes, trace
from ..trials.streams import DEFAULT, source
from .confirm import METHODS
from .extract import OUTPUT, inputs


def inspect(old, new, visibility):
    result = changes(old, new, same_tracker=True)
    lost = np.flatnonzero((old.tracker >= 0) & (new.tracker < 0))
    present = {(int(frame), int(person)): k for (frame, person), k in zip(new.keys, new.tracker)
               if k >= 0}
    isolated = prior = obscured = 0
    for i in lost:
        frame, person = old.keys[i]
        same_before = present.get((frame - 1, person)) == old.tracker[i]
        same_after = present.get((frame + 1, person)) == old.tracker[i]
        prior += int(same_before)
        isolated += int(same_before and same_after)
        obscured += int(visibility[frame, person] < .5)
    return dict(**result, lost_after_same_id=prior, isolated_one_frame_losses=isolated,
                lost_below_half_visibility=obscured)


def analyze(data, cache, visual):
    root = source(data, "frcnn")
    archive = json.loads((visual / "frcnn_confirm.json").read_bytes())
    result = {m: {} for m in METHODS}
    for name in SEQUENCES:
        inputs(cache, name)
        old = trace(root, cache, name, "original", "MOT17")
        gt = np.loadtxt(root / name / "gt/gt.txt", delimiter=",", usecols=(0, 1, 8))
        visible = {(int(t), int(k)): v for t, k, v in gt}
        for method in METHODS:
            path = visual / method / "data" / (name + ".txt")
            if file_hash(path) != archive["sequences"][name]["output_sha256"][method]:
                raise ValueError("Confirmation output changed")
            new = trace(root, visual, name, method, "MOT17")
            if any(v != archive["scores"][method][name][k] for k, v in new.counts.items()):
                raise ValueError("Confirmation score mismatch")
            result[method][name] = inspect(old, new, visible)
    for records in result.values():
        records["COMBINED_SEQ"] = {k: sum(row[k] for row in records.values()) for k in records[SEQUENCES[0]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    result = analyze(args.data, args.cache, args.visual)
    (args.visual / "interruptions.json").write_text(json.dumps(result, indent=2) + "\n")
    for k, rows in result.items():
        print(k, rows["COMBINED_SEQ"])


if __name__ == "__main__":
    main()
