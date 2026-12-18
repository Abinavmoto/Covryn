"""Compare the frozen video profile with the original benchmark and calibration alone."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker, OverlapConfig, TwoStageConfig
from covryn.replay import SIZE, TRACKER

from .evaluate import evaluate
from .run import SEQUENCES, STAGE_CONFIG, covryn_updates, make_tracker, replay
from .setup_baselines import COMMITS


TRACKERS = ["covryn", "calibrated", "overlap25", "video", "bytetrack", "ocsort"]
CHECK = [f"MOT17-{n:02d}-FRCNN" for n in (5, 9, 11)]
SPLITS = {
    "development": [s for s in SEQUENCES if s not in CHECK],
    "diagnostic": CHECK,
    "alternate_detector": [s.replace("FRCNN", "SDP") for s in CHECK],
    "mot20": [f"MOT20-{n:02d}" for n in (1, 2, 3, 5)],
}


def factory(name, fps, width, height):
    if name == "video":
        tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps)
        return covryn_updates(tracker, fps, 1.0)
    if name in ("calibrated", "overlap25"):
        # These ablations retain the original NIS gate of 25. The first uses
        # the release assignment rule, the second the initial overlap policy.
        config = dict(TRACKER, measurement_variance=4.0, max_age_s=1.5 / fps)
        stages = dict(STAGE_CONFIG, new_track_threshold=0.6, min_reactivation_iou=0.2)
        overlap = OverlapConfig() if name == "overlap25" else None
        tracker = MultiObjectTracker(**config, two_stage=TwoStageConfig(**stages), overlap=overlap)
        return covryn_updates(tracker, fps, SIZE / max(width, height))
    return make_tracker(name, fps, width, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/video"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    args = parser.parse_args()
    original = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
    sequences = {}
    for name in SEQUENCES + SPLITS["alternate_detector"]:
        print(f"Replaying {name}", flush=True)
        info = replay(args.data / name, args.output, trackers=TRACKERS, factory=factory)
        if name in SEQUENCES:
            expected = original["sequences"][name]
            for field in ("detector_sha256", "metadata_sha256", "labels_sha256"):
                if info[field] != expected[field]:
                    raise ValueError(f"Changed {field} for {name}")
            if info["output_sha256"]["covryn"] != expected["output_sha256"]["covryn"]:
                raise ValueError(f"Original Covryn output changed for {name}")
        sequences[name] = info

    # Pool FRCNN only. SDP uses the same labels as the diagnostic scenes.
    scores = {}
    combined = {}
    for label, names in (("all_frcnn", SEQUENCES), ("alternate_detector", SPLITS["alternate_detector"])):
        subsets = {k: SPLITS[k] for k in ("development", "diagnostic")} if names == SEQUENCES else {}
        results = evaluate(args.data, args.output, names, TRACKERS, subsets=subsets)
        for seq in names:
            scores[seq] = {k: v[seq] for k, v in results.items()}
        for group in [*subsets, "COMBINED_SEQ"]:
            key = label if group == "COMBINED_SEQ" else group
            combined[key] = {k: v[group] for k, v in results.items()}

    # Keep MOT20's binary scores intact. Evaluate the two Covryn
    # profiles under the MOT20 preprocessing rules, separately from MOT17.
    profiles = ["covryn", "video"]
    for scene in SPLITS["mot20"]:
        print(f"Replaying {scene}", flush=True)
        sequences[scene] = replay(args.mot20 / scene, args.output, trackers=profiles, factory=factory)
    crowd = evaluate(args.mot20, args.output, SPLITS["mot20"], profiles, benchmark="MOT20")
    for scene in SPLITS["mot20"]:
        scores[scene] = {k: v[scene] for k, v in crowd.items()}
    combined["mot20"] = {k: v["COMBINED_SEQ"] for k, v in crowd.items()}
    packages = ("covryn", "trackeval", "numpy", "scipy", "lap", "cython-bbox", "filterpy")
    report = dict(
        dataset="MOT17 train and MOT20 train", profile="MultiObjectTracker.for_video (source build)",
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        packages={p: version(p) for p in packages}, commits=COMMITS,
        splits=SPLITS, combined=combined, sequences=sequences, scores=scores,
    )
    path = args.output / "video_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for split, data in combined.items():
        print(split)
        for name, result in data.items():
            print(name, *(round(result[k], 2) for k in ("HOTA", "MOTA", "IDF1", "IDSW", "FP", "FN")))


if __name__ == "__main__":
    main()
