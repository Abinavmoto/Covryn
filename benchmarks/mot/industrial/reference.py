"""Recheck the earlier DanceTrack development reference separately from the industrial test."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..run import file_hash
from ..visual.compare import POOLED
from .replay import HERE, METHODS, OUT, run
from .score import score_group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    visual = HERE.parent / "visual"
    reference = json.loads((visual / "history/holdout.json").read_bytes())["sequences"]
    previous = json.loads((visual / "movement/results/development.json").read_bytes())["scores"]
    out = OUT / "development"
    for name, spec in reference.items():
        with np.load(args.cache / (name + ".npz"), allow_pickle=False) as cache:
            det = cache["det"]
        for method in METHODS:
            rows, _ = run(method, det, spec["width"], spec["height"], spec["fps"], spec["frames"])
            dest = out / method / "data" / (name + ".txt")
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(rows)
    for name, spec in reference.items():
        if file_hash(args.root / name / "gt/gt.txt") != spec["labels_sha256"]:
            raise ValueError("Different development labels")
    scores, audit = score_group(args.root, out, tuple(reference), 4)
    for name in reference:
        for key, old in (("covryn", "merged"), ("ocsort", "ocsort")):
            for metric in ("FP", "TP", "FN", "IDSW", "Frag"):
                if scores[key][name][metric] != previous[old][name][metric]:
                    raise ValueError(f"Cannot reproduce {key} {metric} on {name}")
    report = dict(development_only=list(reference),
                  pooled={k: v[POOLED] for k, v in scores.items()}, combined_audit=audit["combined"])
    (OUT / "reference.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
