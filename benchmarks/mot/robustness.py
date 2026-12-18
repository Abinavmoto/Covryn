"""Ablations for binary scores and stops during occlusion. See ROBUSTNESS.md."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker

from .baselines import build_tracker
from .evaluate import evaluate
from .run import covryn_updates, replay
from .setup_baselines import COMMITS
from .video import SPLITS


def factory(name, fps, width, height):
    if name in ("bytetrack", "ocsort"):
        update = build_tracker(name, fps, width, height)

        def equal_weight(rows):
            # These adapters require scores. Give every candidate full, equal
            # weight without mutating the detector stream seen by other runs.
            copy = rows.copy()
            copy[:, 4] = 1.0
            return update(copy)

        return equal_weight
    if name not in ("video", "unscored", "recovery"):
        raise ValueError(f"Unknown tracker {name}")
    tracker = MultiObjectTracker.for_video(
        width=width, height=height, fps=fps,
        unscored=name == "unscored", observation_recovery=name == "recovery",
    )
    return covryn_updates(tracker, fps, 1.0)


def check_input(name, info, original):
    reference = original["sequences"][name]
    for key in ("metadata_sha256", "labels_sha256", "detector_sha256"):
        if info[key] != reference[key]:
            raise ValueError(f"Changed {key} for {name}")
    if info["output_sha256"]["video"] != reference["output_sha256"]["video"]:
        raise ValueError(f"Video baseline changed for {name}")


def run(root, output, split, trackers, original):
    names = SPLITS[split]
    sequences = {}
    for name in names:
        print(f"Replaying {name}", flush=True)
        info = replay(root / name, output, trackers=trackers, factory=factory)
        check_input(name, info, original)
        sequences[name] = info
    scores = evaluate(root, output, names, trackers,
                      benchmark="MOT20" if split == "mot20" else "MOT17", include_tp=True)
    return dict(sequences=sequences, scores=scores)


def report(groups):
    packages = ["covryn", "trackeval", "numpy", "scipy"]
    references = "bytetrack" in groups["mot20"]["scores"]
    if references:
        packages.extend(["lap", "cython-bbox", "filterpy"])
    return dict(
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        packages={p: version(p) for p in packages}, commits=COMMITS if references else {},
        policies=dict(video="Original scores", unscored="Ignore confidence for all rows",
                      references="All rows, uniform score 1", recovery="Original scores, observation recovery"),
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/robustness"))
    parser.add_argument("--covryn-only", action="store_true", help="Skip ByteTrack and OC-SORT")
    args = parser.parse_args()
    original = json.loads(Path(__file__).with_name("video_results.json").read_text(encoding="utf-8"))
    crowd = ["video", "unscored"]
    if not args.covryn_only:
        crowd.extend(["bytetrack", "ocsort"])
    groups = {}
    for split in ("diagnostic", "alternate_detector"):
        # Include unscored matching on detectors with fractional scores to
        # measure the cost of discarding useful confidence information.
        groups[split] = run(args.data, args.output, split, ["video", "recovery", "unscored"], original)
    groups["mot20"] = run(args.mot20, args.output, "mot20", crowd, original)
    result = report(groups)
    for split, group in groups.items():
        for name, scores in group["scores"].items():
            print(split, name, scores["COMBINED_SEQ"])
    path = args.output / "robustness_results.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
