"""Run only the small edge correction on two other detectors of the same scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

from ...dense import check_inputs
from ...evidence import GROUPS
from ...run import file_hash, write_frame
from ...trials.forecast import RESULTS
from ...trials.paired import changes, trace
from ...trials.streams import DEFAULT, archive, frames, load, source
from ..extract import OUTPUT
from .experiment import totals, verified
from .policy import geometry


def run(group, data, cache, out):
    root = source(data, group)
    baseline = archive(group)
    expected = json.loads((RESULTS / (group + ".json")).read_bytes())["sequences"]
    names = GROUPS[group]
    check_inputs(root, baseline["sequences"], names)
    paired, delta, hashes = {}, {}, {}
    for n in names:
        if file_hash(cache / (n + ".npy")) != expected[n]["features_sha256"]:
            raise ValueError(f"Changed feature cache on {n}")
        w, h, _, rows = load(cache, n)
        path = out / "edge" / "data" / (n + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="ascii", newline="\n") as f:
            for t, current in enumerate(frames(rows, baseline["sequences"][n]["frames"]), 1):
                boxes = geometry(current, np.zeros(len(current)), np.array([w, h]), None)[0]
                write_frame(f, t, ((*b, k) for b, k in zip(boxes, current[:, 1], strict=True)))
        hashes[n] = file_hash(path)
        old = verified(root, cache, n, "original", baseline["scores"]["original"][n],
                       expected[n]["original_sha256"])
        new = trace(root, out, n, "edge", "MOT17")
        paired[n] = changes(old, new, same_tracker=True)
        delta[n] = {k: v - old.counts[k] for k, v in new.counts.items()}
    for records in (paired, delta):
        records["COMBINED_SEQ"] = totals(records, names)
    return dict(output_sha256=hashes, delta=delta, paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=OUTPUT / "repairs")
    args = parser.parse_args()
    result = {g: run(g, args.data, args.cache, args.out) for g in ("sdp", "dpm")}
    (args.out / "transfer.json").write_text(json.dumps(result, indent=2) + "\n")
    for g, report in result.items():
        print(g, report["delta"]["COMBINED_SEQ"])
