"""Exploratory confirmation policies designed after inspecting the first trials."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from ..dense import check_inputs
from ..evaluate import evaluate
from ..run import SEQUENCES, file_hash, write_frame
from ..trials.streams import DEFAULT, archive, frames, source
from .compare import decision, read_features, references
from .extract import OUTPUT, group, inputs
from .policy import Policies

METHODS = ("majority", "entry", "grace")


def confirm(decisions):
    """Return keep masks. A verifier that abstained cannot veto a report."""
    hog, nano, zoom, stable = (decisions[k][0] for k in ("hog", "nanodet", "zoom", "streak"))
    votes = np.stack([~hog, ~nano, ~zoom]).sum(axis=0)
    return dict(majority=votes < 2, entry=zoom & (stable | nano))


class Confirmation:
    """Also try protecting the first negative after a majority pass.

    The raw vote, never the grace decision, becomes next frame's memory.
    A missing ID clears memory. No future frame can revise the result.
    """

    def __init__(self):
        self.previous = set()

    def update(self, ids, decisions):
        keep = confirm(decisions)
        prior = np.fromiter((k in self.previous for k in ids), dtype=bool, count=len(ids))
        self.previous = set(ids[keep["majority"]])
        keep["grace"] = keep["majority"] | prior
        return keep


def emit(cache, visual, name):
    _, _, fps, length, rows, risk = inputs(cache, name)
    zoom, other, info = read_features(visual, name, length, fps, len(rows))
    paths = {m: visual / m / "data" / (name + ".txt") for m in METHODS}
    state, vote = Policies(), Confirmation()
    offset = 0
    with ExitStack() as stack:
        files = {}
        for k, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[k] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        for frame, current in enumerate(frames(rows, length), 1):
            sl = slice(offset, offset + len(current))
            decisions = state.update(current, risk[sl], zoom[sl], other[sl])
            for k, keep in vote.update(current[:, 1], decisions).items():
                write_frame(files[k], frame, ((*r[2:6], r[1]) for r in current[keep]))
            offset += len(current)
    return dict(**info, output_sha256={k: file_hash(p) for k, p in paths.items()})


def run(label, data, cache, visual):
    names = SEQUENCES if label == "frcnn" else [label]
    g = group(names[0])
    root = source(data, g)
    records = archive(g)["sequences"]
    check_inputs(root, {n: records[n] for n in names}, names)
    original, control = references(names)
    meta = {name: emit(cache, visual, name) for name in names}
    scores = evaluate(root, visual, names, METHODS, benchmark=names[0][:5],
                      include_tp=True, include_frag=True)
    return dict(group=label, lookahead=0, exploratory=True, sequences=meta,
                scores=scores, failures=decision(scores, original, control))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=("frcnn", "MOT20-01", "MOT20-02"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--require-win", choices=METHODS)
    args = parser.parse_args()
    result = run(args.group, args.data, args.cache, args.visual)
    path = args.visual / f"{args.group}_confirm.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, scores in result["scores"].items():
        print(k, scores["COMBINED_SEQ"], flush=True)
    if args.require_win:
        failures = result["failures"][args.require_win]
        if any(failures.values()):
            raise SystemExit("\n".join(failures["vs_merged"] + failures["vs_ocsort"]))


if __name__ == "__main__":
    main()
