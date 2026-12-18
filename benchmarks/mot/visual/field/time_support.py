"""Incremental cost of running a second tracker and pairing it with current reports."""

import argparse
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from ...baselines import build_tracker
from ...run import write_frame
from ...trials.streams import frames
from ..holdout.inputs import digest
from .controls import LOCK
from .replay import HERE, OUT, load, specs
from .reuse import pairs


def measure(cache):
    baseline = json.loads((HERE / "results/controls.json").read_bytes())
    manifest = json.loads((HERE / "frozen.json").read_bytes())
    if baseline["manifest_sha256"] != LOCK or sha256((HERE / "frozen.json").read_bytes()).hexdigest() != LOCK:
        raise ValueError("Wrong tracker references")
    samples = []
    for n, s in specs("holdout").items():
        data = load(cache, n)
        if digest(data) != manifest["sequences"][n]["inputs"]:
            raise ValueError("Wrong inputs")
        byte = build_tracker("bytetrack", s["fps"], s["width"], s["height"])
        writer = StringIO()
        blocks = [frames(data[k], s["frames"]) for k in ("rows", "det")]
        for t, (rows, det) in enumerate(zip(*blocks, strict=True), 1):
            start = perf_counter_ns()
            current = byte(det[:, 1:6])
            middle = perf_counter_ns()
            pairs(rows[:, 2:6], current[:, :4])
            end = perf_counter_ns()
            samples.append((middle - start, end - middle, end - start))
            write_frame(writer, t, current)
        if sha256(writer.getvalue().encode("ascii")).hexdigest() != baseline["outputs"][n]["bytetrack"]:
            raise ValueError("ByteTrack output changed")
    stats = np.percentile(np.array(samples) / 1e6, [50, 95, 99], axis=0).T
    values = {k: dict(zip(("p50", "p95", "p99"), np.round(v, 6).tolist(), strict=True))
              for k, v in zip(("byte", "pair", "increment"), stats, strict=True)}
    return dict(frames=len(samples), milliseconds=values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=OUT / "holdout")
    print(json.dumps(measure(parser.parse_args().cache), indent=2))
