"""Measure a streaming Python loop on the locked detections without reading labels."""

import argparse
from hashlib import sha256
from io import StringIO
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from covryn import MultiObjectTracker

from ...baselines import build_tracker
from ...run import write_frame
from ...trials.streams import frames
from ..holdout.inputs import digest
from .policy import Combined, PRIMARY
from .replay import HERE, OUT, load, specs


def time_clip(name, spec, data, record):
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    src = MultiObjectTracker.for_video(
        width=width, height=height, fps=fps, shared_motion=True, dense=False, unscored=False)
    oc = build_tracker("ocsort", fps, width, height)
    method = Combined()
    writers = {k: StringIO() for k in ("merged", PRIMARY, "ocsort")}
    samples = []
    for t, det in enumerate(frames(data["det"], spec["frames"]), 1):
        start = perf_counter_ns()
        boxes = det[:, 1:5].tolist()
        tracks = src.update((t - 1) / fps, boxes, scores=det[:, 5].tolist(), class_ids=[1] * len(boxes))
        links = {a.track_id: a.detection_index for a in src.associations()}
        obs = np.array([(t, r.id, *r.bbox, 1, r.confidence, *boxes[links[r.id]],
                         round(r.age_s * fps) + 1) for r in tracks if r.confirmed and r.observed],
                       dtype=float).reshape(-1, 13)
        mid = perf_counter_ns()
        combined = method.update(obs, det)
        end = perf_counter_ns()
        reference = oc(det[:, 1:6])
        last = perf_counter_ns()
        samples.append([mid - start, end - mid, end - start, last - end])
        write_frame(writers["merged"], t, ((*r[2:6], r[1]) for r in obs))
        write_frame(writers[PRIMARY], t, combined)
        write_frame(writers["ocsort"], t, reference)
    for key, output in writers.items():
        if sha256(output.getvalue().encode("ascii")).hexdigest() != record["outputs"][key]:
            raise ValueError(f"Different report stream for {key} on {name}")
    return np.array(samples) / 1e6


def measure(cache, repeats):
    manifest = json.loads((HERE / "frozen.json").read_bytes())
    videos = specs("holdout")
    data = {n: load(cache, n) for n in videos}
    if repeats < 1:
        raise ValueError("Expected at least one full pass")
    for name, arrays in data.items():
        if digest(arrays) != manifest["sequences"][name]["inputs"]:
            raise ValueError(f"Changed inputs for {name}")
    samples = np.vstack([time_clip(n, s, data[n], manifest["sequences"][n])
                         for _ in range(repeats) for n, s in videos.items()])
    keys = ("source_with_evidence", "extra_only", "source_plus_extra", "ocsort")
    percentiles = np.percentile(samples, [50, 95, 99], axis=0).T
    times = {k: dict(zip(("p50", "p95", "p99"), np.round(v, 6).tolist(), strict=True))
             for k, v in zip(keys, percentiles, strict=True)}
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next((row.split(":", 1)[1].strip() for row in Path("/proc/cpuinfo").read_text().splitlines()
                    if row.startswith("model name")), cpu)
    return dict(cpu=cpu, python=platform.python_version(), numpy=np.__version__,
                repeats=repeats, frames=len(samples), milliseconds=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=OUT / "holdout")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(measure(args.cache, args.repeats), indent=2))
