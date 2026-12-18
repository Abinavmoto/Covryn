"""Compare shared motion with archived MOT17 runs, one detector at a time."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker

from .dense import replay_checked
from .evaluate import evaluate
from .run import SEQUENCES, covryn_updates
from .video import SPLITS


ARCHIVE = Path(__file__).with_name("video_results.json")
REFERENCES = ("video", "ocsort")
OPTIONS = dict(shared_motion=True)


def factory(_name, fps, width, height):
    tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps, **OPTIONS)
    return covryn_updates(tracker, fps, 1.0)


def check_target(scores, references, per_video):
    """With fixed GT, every extra miss represents a drop in recall."""
    pooled = scores["COMBINED_SEQ"]
    if pooled["IDSW"] >= references["ocsort"]["IDSW"]:
        raise ValueError("Expected fewer total ID switches than OC-SORT")
    if pooled["FN"] > references["video"]["FN"]:
        raise ValueError("Pooled recall fell below the video baseline")
    for name, old in per_video.items():
        if scores[name]["FN"] > old["video"]["FN"]:
            raise ValueError(f"Recall fell below the video baseline on {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/shared_motion"))
    parser.add_argument("--alternate", action="store_true",
                        help="Run the three SDP controls separately from Faster R-CNN")
    parser.add_argument("--check", action="store_true",
                        help="Require fewer pooled switches than OC-SORT and no per-video recall loss vs video")
    args = parser.parse_args()
    source = ARCHIVE.read_bytes()
    previous = json.loads(source)
    group = "alternate_detector" if args.alternate else "all_frcnn"
    detector = "SDP" if args.alternate else "FRCNN"
    names = SPLITS["alternate_detector"] if args.alternate else SEQUENCES
    references = previous["combined"][group]
    archived = {k: v for k, v in previous["sequences"].items() if k.endswith("-" + detector)}
    sequences = replay_checked(args.data, args.output, archived, "shared_motion", factory, names)
    scores = evaluate(args.data, args.output, names, ["shared_motion"], benchmark="MOT17", include_tp=True)
    report = dict(
        dataset=f"MOT17 train / {detector} public detections", python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        packages={key: version(key) for key in ("covryn", "trackeval", "numpy", "scipy")},
        baseline=dict(file=ARCHIVE.name, sha256=sha256(source).hexdigest(), group=group, trackers=REFERENCES),
        for_video=OPTIONS, sequences=sequences, scores=scores,
    )
    for name in REFERENCES:
        print("Archived", name, references[name])
    print("Replayed shared motion", scores["shared_motion"]["COMBINED_SEQ"])
    path = args.output / ("shared_motion_sdp_results.json" if args.alternate else "shared_motion_results.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    if args.check:
        check_target(scores["shared_motion"], references, {s: previous["scores"][s] for s in names})
        print("Switch and recall targets met")


if __name__ == "__main__":
    main()
