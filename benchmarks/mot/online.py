"""Measure causal box estimates against the frozen online profiles."""

import argparse
from configparser import ConfigParser
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker

from . import extent
from .dense import check_inputs
from .evaluate import evaluate
from .run import SEQUENCES, file_hash, load_frames, write_frame
from .setup_baselines import COMMITS
from .video import SPLITS


GROUPS = {
    "frcnn": ("shared_motion_results.json", "shared_motion", SEQUENCES, "full"),
    "dense": ("dense_results.json", "dense", SPLITS["mot20"], "visible"),
    "sdp": ("shared_motion_sdp_results.json", "shared_motion", SPLITS["alternate_detector"], "full"),
    "sdp_extra": ("shared_motion_sdp_extra_results.json", "shared_motion",
                  [s.replace("FRCNN", "SDP") for s in SPLITS["development"]], "full"),
}


def replay(directory, output, reference, profile, options, policy, *, edges_only=False):
    config = ConfigParser()
    config.read(directory / "seqinfo.ini", encoding="utf-8")
    info = config["Sequence"]
    length, fps = info.getint("seqLength"), info.getint("frameRate")
    width, height = info.getint("imWidth"), info.getint("imHeight")
    if (length, fps, info["name"]) != (reference["frames"], reference["fps"], directory.name):
        raise ValueError(f"Changed metadata for {directory.name}")
    tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps, **options)
    paths = {key: output / key / "data" / (directory.name + ".txt") for key in (profile, "online", "measured")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    pairs = sha256()
    emitted = changed = detections = 0
    with (paths[profile].open("w", encoding="ascii", newline="\n") as original,
          paths["measured"].open("w", encoding="ascii", newline="\n") as measured,
          paths["online"].open("w", encoding="ascii", newline="\n") as candidate):
        for frame, rows in enumerate(load_frames(directory / "det/det.txt", length), 1):
            detections += len(rows)
            boxes = rows[:, :4].tolist()
            tracks = tracker.update((frame - 1) / fps, boxes, scores=rows[:, 4].tolist(),
                                    class_ids=[1] * len(rows))
            baseline = {t.id: t.bbox for t in tracks if t.confirmed and t.observed}
            associations = tracker.associations()
            links = {a.track_id: a.detection_index for a in associations}
            estimates = extent.estimate(tracks, associations, boxes, width=width,
                                        height=height, extent=policy,
                                        scored=not edges_only and not options.get("unscored", False))
            if tuple(estimates) != tuple(baseline):
                raise ValueError(f"Frame or identity changed in {directory.name} at {frame}")
            for key, box in estimates.items():
                pairs.update(f"{frame},{key}\n".encode("ascii"))
                emitted += 1
                changed += int(tuple(baseline[key]) != box)
            write_frame(original, frame, ((*box, key) for key, box in baseline.items()))
            write_frame(measured, frame, ((*boxes[links[key]], key) for key in baseline))
            write_frame(candidate, frame, ((*box, key) for key, box in estimates.items()))
    hashes = {key: file_hash(path) for key, path in paths.items()}
    if detections != reference["detections"] or hashes[profile] != reference["output_sha256"][profile]:
        raise ValueError(f"Baseline changed for {directory.name}")
    return dict(reference, output_sha256=hashes, frame_id_sha256=pairs.hexdigest(),
                emitted=emitted, changed=changed)


def failures(scores, baseline):
    problems = []
    for name, old in baseline.items():
        new = scores[name]
        if new["TP"] + new["FN"] != old["TP"] + old["FN"]:
            raise ValueError(f"Evaluated ground truth changed on {name}")
        if new["TP"] < old["TP"]:
            problems.append(f"{name} lost matches")
        if new["IDSW"] > old["IDSW"]:
            problems.append(f"{name} added switches")
    new, old = scores["COMBINED_SEQ"], baseline["COMBINED_SEQ"]
    if new["FP"] >= old["FP"]:
        problems.append("False positives did not decrease")
    for key in ("HOTA", "IDF1"):
        if new[key] < old[key]:
            problems.append(f"Pooled {key} fell")
    return problems


def reference_scores(group, sequences):
    """Read pinned OC-SORT results, checking the exact inputs and group."""
    base = Path(__file__).parent
    if group == "dense":
        archive = json.loads((base / "robustness_results.json").read_bytes())
        run = archive["groups"]["mot20"]
        scores = run["scores"]["ocsort"]["COMBINED_SEQ"]
        commit = archive["commits"]["ocsort"]
        names = list(run["sequences"])
    elif group == "frcnn":
        run = json.loads((base / "video_results.json").read_bytes())
        scores = run["combined"]["all_frcnn"]["ocsort"]
        commit = run["commits"]["ocsort"]
        names = [name for name in run["sequences"] if name.endswith("-FRCNN")]
    else:
        run = json.loads((base / "online_results" / "ocsort_sdp_results.json").read_bytes())
        scores = run["scores"]["ocsort"][group]
        commit = run["source"]["commit"]
        names = run["subsets"][group]
    if commit != COMMITS["ocsort"] or names != list(sequences):
        raise ValueError("OC-SORT revision or evaluation group differs")
    for name, data in sequences.items():
        for key in ("frames", "fps", "detections", "detector_sha256", "metadata_sha256", "labels_sha256"):
            if data[key] != run["sequences"][name][key]:
                raise ValueError(f"OC-SORT input mismatch on {name} for {key}")
    return scores


def comparison_failures(candidate, reference):
    problems = []
    for key in ("FP", "IDSW"):
        if candidate[key] >= reference[key]:
            problems.append(f"Did not beat OC-SORT on {key}")
    if candidate["FN"] > reference["FN"]:
        problems.append("Lower recall than OC-SORT")
    for key in ("IDF1", "HOTA"):
        if candidate[key] < reference[key]:
            problems.append(f"Lower {key} than OC-SORT")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--edges-only", action="store_true",
                        help="Ablation disabling centre adjustment, leaving the tracker unchanged")
    parser.add_argument("--check", action="store_true", help="Fail on a regression against the original profile")
    parser.add_argument("--require-win", action="store_true",
                        help="Require --check plus fewer FP and switches than OC-SORT without losing recall, IDF1 or HOTA")
    args = parser.parse_args()
    if args.output is None:
        args.output = Path("benchmark-output") / ("online-edges" if args.edges_only else "online")
    archive, profile, names, policy = GROUPS[args.group]
    source = Path(__file__).with_name(archive).read_bytes()
    previous = json.loads(source)
    root, benchmark = (args.mot20, "MOT20") if args.group == "dense" else (args.data, "MOT17")
    check_inputs(root, previous["sequences"], names)
    sequences = {}
    for name, reference in previous["sequences"].items():
        print(f"Tracking {name}", flush=True)
        sequences[name] = replay(root / name, args.output, reference, profile, previous["for_video"], policy,
                                 edges_only=args.edges_only)
    scores = evaluate(root, args.output, names, ["online"], benchmark=benchmark, include_tp=True)
    baseline = previous["scores"][profile]
    problems = failures(scores["online"], baseline)
    report = dict(
        dataset=previous["dataset"], group=args.group, python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        packages={key: version(key) for key in ("covryn", "trackeval", "numpy", "scipy")},
        baseline=dict(file=archive, sha256=sha256(source).hexdigest(), tracker=profile),
        for_video=previous["for_video"], extent=policy, lookahead=0,
        source_sha256=file_hash(Path(extent.__file__)), sequences=sequences,
        scores=scores, failed_checks=problems,
    )
    if args.edges_only:
        report["ablation"] = "edges_only"
    path = args.output / f"{args.group}_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Baseline", baseline["COMBINED_SEQ"])
    print("Candidate", scores["online"]["COMBINED_SEQ"])
    print(f"Wrote {path}")
    reference = reference_scores(args.group, sequences)
    gap = comparison_failures(scores["online"]["COMBINED_SEQ"], reference)
    print("OC-SORT", reference)
    print("Comparison", gap)
    if args.require_win:
        problems = problems + gap
    if (args.check or args.require_win) and problems:
        raise SystemExit(", ".join(problems))


if __name__ == "__main__":
    main()
