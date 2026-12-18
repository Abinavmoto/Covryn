"""Exploratory diagnostic. How many errors could a second visual check see?"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..evidence import GROUPS
from ..run import file_hash
from .forecast import RESULTS
from .paired import trace
from .streams import DEFAULT, archive, frames, load, source


class Shortlist:
    """Spend one query per N observations, using only the current frame's ranking."""

    def __init__(self, interval):
        if interval < 1 or not isinstance(interval, int):
            raise ValueError("Expected a positive integer interval")
        self.interval = interval
        self.credit = 0

    def update(self, risk):
        count, self.credit = divmod(self.credit + len(risk), self.interval)
        return np.argsort(-risk, kind="stable")[:count]


def coverage(rows, risk, status, length, interval):
    """Select before inspecting labels. Expected random hits use the same frame quotas."""
    selector = Shortlist(interval)
    offset = reviewed = tp = fp = 0
    expected = 0.
    for current in frames(rows, length):
        end = offset + len(current)
        high = selector.update(risk[offset:end])
        labels = status[offset:end]
        if len(high):
            reviewed += len(high)
            tp += int(np.sum(labels[high] == 1))
            fp += int(np.sum(labels[high] == 0))
            expected += len(high) * float(np.mean(labels == 0))
        offset = end
    if reviewed != len(rows) // interval or len(rows) != len(status) or len(rows) != len(risk):
        raise ValueError("Unexpected shortlist length or mismatched assignments")
    return dict(reviewed=reviewed, fp=fp, tp=tp, ignored=reviewed - fp - tp, random_expected_fp=expected)


def diagnostic(group, data, cache):
    run = archive(group)
    prior = json.loads((RESULTS / (group + ".json")).read_bytes())
    root = source(data, group)
    result = {str(percent): {} for percent in (5, 10, 20)}
    for name, meta in run["sequences"].items():
        print("Checking", name, flush=True)
        risk_path = cache / (name + ".risk.npy")
        hashes = prior["sequences"][name]
        if (file_hash(risk_path) != hashes["risk_sha256"]
                or file_hash(cache / (name + ".npy")) != hashes["features_sha256"]
                or file_hash(cache / "original/data" / (name + ".txt")) != hashes["original_sha256"]
                or file_hash(root / name / "gt/gt.txt") != meta["labels_sha256"]
                or file_hash(root / name / "seqinfo.ini") != meta["metadata_sha256"]):
            raise ValueError(f"Changed inputs for {name}")
        _, _, _, rows = load(cache, name)
        risk = np.load(risk_path)
        old = trace(root, cache, name, "original", name[:5])
        if any(run["scores"]["original"][name][k] != v for k, v in old.counts.items()):
            raise ValueError(f"Unverified original assignments for {name}")
        for pct, records in result.items():
            records[name] = coverage(rows, risk, old.status, meta["frames"], 100 // int(pct))
    for records in result.values():
        records["COMBINED_SEQ"] = {k: sum(r[k] for r in records.values())
                                   for k in next(iter(records.values()))}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    results = {g: diagnostic(g, args.data, args.cache) for g in GROUPS}
    (args.cache / "budget.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
