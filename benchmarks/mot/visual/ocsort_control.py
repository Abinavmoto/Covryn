"""One causal change to pinned OC-SORT on all seven MOT17 FRCNN train streams."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from benchmarks.mot import run
from benchmarks.mot.baselines import _load, build_tracker
from benchmarks.mot.evaluate import evaluate
from benchmarks.mot.setup_baselines import COMMITS, FILES, REPOS
from benchmarks.mot.trials.paired import changes, trace


METHODS = ("ocsort", "ocsort_one")


def factory(name, fps, width, height):
    if name == "ocsort":
        return build_tracker(name, fps, width, height)
    if name != "ocsort_one":
        raise ValueError(f"Unexpected method {name}")
    # Independent upstream instance and ID counter for each stream.
    tracker = _load("ocsort").OCSort(det_thresh=0.5, use_byte=False, min_hits=1)
    size = (height, width)

    def update(detections):
        rows = np.array(detections, dtype=np.float64, copy=True)
        return np.asarray(tracker.update(rows, size, size), dtype=np.float64).reshape(-1, 5)

    return update


def _rows(path, status):
    rows = {}
    with path.open(encoding="ascii") as stream:
        for line, outcome in zip(stream, status, strict=True):
            frame, identity, rest = line.split(",", 2)
            rows[int(frame), int(identity)] = (rest, int(outcome))
    if len(rows) != len(status):
        raise ValueError("Duplicate frame and track ID")
    return rows


def _contrast(root, output, name):
    old, new = [trace(root, output, name, method, "MOT17") for method in METHODS]
    a, b = [_rows(output / method / "data" / f"{name}.txt", record.status)
            for method, record in zip(METHODS, (old, new))]
    both = a.keys() & b.keys()
    if any(a[k][0] != b[k][0] for k in both):
        raise ValueError("A shared prediction changed coordinates")
    added = b.keys() - a.keys()
    removed = a.keys() - b.keys()
    if any(frame > 3 for frame, _ in removed):
        raise ValueError("Default-only prediction outside the startup window")
    return {
        "rows_shared": len(both),
        "rows_shared_status_changed": sum(a[k][1] != b[k][1] for k in both),
        "rows_removed_in_first_three": len(removed),
        "rows_added_in_first_three": sum(frame <= 3 for frame, _ in added),
        "rows_added_later": sum(frame > 3 for frame, _ in added),
        "added_TP": sum(b[k][1] == 1 for k in added),
        "added_FP": sum(b[k][1] == 0 for k in added),
        "added_ignored": sum(b[k][1] == -1 for k in added),
        **changes(old, new, same_tracker=True),
    }


def experiment(root, output):
    archive = Path(run.__file__).with_name("video_results.json")
    original = json.loads(archive.read_bytes())
    if original["commits"]["ocsort"] != COMMITS["ocsort"]:
        raise ValueError("OC-SORT version differs from the reference")
    sequences = {}
    for name in run.SEQUENCES:
        print(f"Replaying {name}", flush=True)
        info = run.replay(root / name, output, trackers=METHODS, factory=factory)
        ref = original["sequences"][name]
        for key in ("frames", "fps", "detections", "detector_sha256", "metadata_sha256", "labels_sha256"):
            if info[key] != ref[key]:
                raise ValueError(f"Changed {key} for {name}")
        if info["output_sha256"]["ocsort"] != ref["output_sha256"]["ocsort"]:
            raise ValueError(f"Default trajectories changed for {name}")
        sequences[name] = info
    scores = evaluate(root, output, run.SEQUENCES, list(METHODS), include_tp=True, include_frag=True)
    for name, values in scores["ocsort"].items():
        ref = (original["combined"]["all_frcnn"] if name == "COMBINED_SEQ" else original["scores"][name])
        if any(values[k] != v for k, v in ref["ocsort"].items()):
            raise ValueError(f"Default scores changed for {name}")
    contrast = {name: _contrast(root, output, name) for name in run.SEQUENCES}
    contrast["COMBINED_SEQ"] = {k: sum(row[k] for row in contrast.values()) for k in contrast[run.SEQUENCES[0]]}
    return dict(
        dataset="MOT17 train / FRCNN", lookahead=0,
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        packages={p: version(p) for p in ("trackeval", "numpy", "scipy", "lap", "filterpy")},
        repository=REPOS["ocsort"], commit=COMMITS["ocsort"], files_sha256=FILES["ocsort"],
        reference_sha256=run.file_hash(archive), det_thresh=0.5, use_byte=False,
        min_hits={"ocsort": 3, "ocsort_one": 1}, sequences=sequences, scores=scores, contrast=contrast,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/visual/control"))
    args = parser.parse_args()
    report = experiment(args.data, args.output)
    path = args.output / "ocsort_control.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for method in METHODS:
        print(method, report["scores"][method]["COMBINED_SEQ"])
    print(report["contrast"]["COMBINED_SEQ"])


if __name__ == "__main__":
    main()
