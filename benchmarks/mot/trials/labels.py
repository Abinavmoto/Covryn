"""Extract development targets only, never labels from the other streams."""

import argparse
from pathlib import Path

import numpy as np

from ..run import file_hash
from .paired import trace
from .streams import DEFAULT, DEV, archive, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in DEV:
        group = "dense" if name.startswith("MOT20") else "frcnn"
        root = source(args.data, group)
        run = archive(group)
        meta = run["sequences"][name]
        path = args.cache / "original" / "data" / (name + ".txt")
        if (file_hash(path) != meta["output_sha256"]["original"]
                or file_hash(root / name / "gt/gt.txt") != meta["labels_sha256"]):
            raise ValueError(f"Changed input on {name}")
        assignment = trace(root, args.cache, name, "original", name[:5])
        if any(run["scores"]["original"][name][k] != v for k, v in assignment.counts.items()):
            raise ValueError(f"Changed assignment counts on {name}")
        np.save(args.cache / (name + ".status.npy"), assignment.status)


if __name__ == "__main__":
    main()
