"""Replay dense tracking on the inputs archived in the MOT20 equal-weight comparison."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker

from .evaluate import evaluate
from .run import covryn_updates, file_hash, replay
from .video import SPLITS


ARCHIVE = Path(__file__).with_name("robustness_results.json")
REFERENCES = ("unscored", "bytetrack", "ocsort")
OPTIONS = dict(unscored=True, dense=True)


def factory(_name, fps, width, height):
    tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps, **OPTIONS)
    return covryn_updates(tracker, fps, 1.0)


def check_inputs(root, sequences, expected_names=None):
    if list(sequences) != (SPLITS["mot20"] if expected_names is None else expected_names):
        raise ValueError("Sequence list or order differs from the archived comparison")
    # Hash the original files before replay. The shared loader preserves row
    # order within each frame, including ties between equal scores.
    for name, reference in sequences.items():
        for field, file in (("detector_sha256", "det/det.txt"), ("labels_sha256", "gt/gt.txt"),
                            ("metadata_sha256", "seqinfo.ini")):
            if file_hash(root / name / file) != reference[field]:
                raise ValueError(f"Changed {file} for {name}")


def replay_checked(root, output, archived, tracker, make_tracker, expected_names=None):
    check_inputs(root, archived, expected_names)
    sequences = {}
    for name, reference in archived.items():
        print(f"Replaying {name}", flush=True)
        info = replay(root / name, output, trackers=[tracker], factory=make_tracker)
        for key in ("frames", "fps", "detections", "detector_sha256", "labels_sha256", "metadata_sha256"):
            if info[key] != reference[key]:
                raise ValueError(f"Changed {key} for {name}")
        sequences[name] = info
    return sequences


def check_target(dense, references):
    """Compare integer counts so a small recall drop cannot hide in rounding."""
    for name, old in references["unscored"].items():
        new = dense[name]
        if new["TP"] + new["FN"] != old["TP"] + old["FN"]:
            raise ValueError(f"Evaluated ground truth changed for {name}")
        if new["TP"] < old["TP"]:
            raise ValueError(f"Recall fell below the equal-weight baseline on {name}")
    if dense["COMBINED_SEQ"]["IDSW"] >= references["ocsort"]["COMBINED_SEQ"]["IDSW"]:
        raise ValueError("Expected fewer total ID switches than OC-SORT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/dense"))
    parser.add_argument("--check", action="store_true",
                        help="Require lower pooled IDSW than OC-SORT and no per-video recall loss vs unscored")
    args = parser.parse_args()
    source = ARCHIVE.read_bytes()
    previous = json.loads(source)["groups"]["mot20"]
    sequences = replay_checked(args.mot20, args.output, previous["sequences"], "dense", factory)
    scores = evaluate(args.mot20, args.output, list(sequences), ["dense"], benchmark="MOT20", include_tp=True)
    report = dict(
        dataset="MOT20 train", python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        packages={key: version(key) for key in ("covryn", "trackeval", "numpy", "scipy")},
        baseline=dict(file=ARCHIVE.name, sha256=sha256(source).hexdigest(), group="mot20", trackers=REFERENCES),
        for_video=OPTIONS, sequences=sequences, scores=scores,
    )
    for name in REFERENCES:
        print("Archived", name, previous["scores"][name]["COMBINED_SEQ"])
    print("Replayed dense", scores["dense"]["COMBINED_SEQ"])
    path = args.output / "dense_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    if args.check:
        check_target(scores["dense"], previous["scores"])
        print("Switch and recall targets met")


if __name__ == "__main__":
    main()
