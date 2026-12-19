"""Test observation support and one-frame coverage without changing the tracker."""

import argparse
from collections import Counter
from configparser import ConfigParser
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker

from . import support
from .baselines import build_tracker
from .dense import check_inputs
from .evaluate import evaluate
from .run import SEQUENCES, file_hash, load_frames, write_frame
from .setup_baselines import COMMITS
from .video import SPLITS

METHODS = ("original", "gate", "observed", "coverage", "bridged")
REFERENCES = ("bytetrack", "ocsort")
GROUPS = {"frcnn": SEQUENCES, "dense": SPLITS["mot20"], **{
    d: [s.replace("FRCNN", d.upper()) for s in SEQUENCES] for d in ("sdp", "dpm")
}}


def _emit(files, method, frame, boxes):
    write_frame(files[method], frame, ((*b, k) for k, b in boxes.items()))


def replay(directory, output, group):
    config = ConfigParser()
    metadata = directory / "seqinfo.ini"
    config.read(metadata, encoding="utf-8")
    info = config["Sequence"]
    length, fps, width, height = (info.getint(k) for k in ("seqLength", "frameRate", "imWidth", "imHeight"))
    if min(length, fps, width, height) <= 0 or directory.name != info["name"]:
        raise ValueError(f"Invalid metadata for {directory.name}")
    dense = group == "dense"
    options = dict(unscored=True, dense=True) if dense else dict(shared_motion=True)
    tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps, **options)
    policy = support.Support(width, height, fps, scored=not dense)
    references = {k: build_tracker(k, fps, width, height) for k in REFERENCES} if group in ("sdp", "dpm") else {}
    paths = {k: output / k / "data" / (directory.name + ".txt") for k in (*METHODS, *references)}
    log = output / "decisions" / (directory.name + ".jsonl")
    detection_file = directory / "det/det.txt"
    totals = Counter()
    with ExitStack() as stack:
        def writer(path):
            path.parent.mkdir(exist_ok=True, parents=True)
            return stack.enter_context(path.open("w", encoding="ascii", newline="\n"))

        decisions = writer(log)
        files = {k: writer(p) for k, p in paths.items()}
        for frame, rows in enumerate(load_frames(detection_file, length, margins=group == "dpm"), 1):
            for k, update in references.items():
                write_frame(files[k], frame, update(rows))
            boxes = rows[:, :4].tolist()
            tracks = tracker.update((frame - 1) / fps, boxes, scores=rows[:, 4].tolist(),
                                    class_ids=[1] * len(rows))
            original = {t.id: tuple(t.bbox) for t in tracks if t.confirmed and t.observed}
            result = policy.update(tracks, tracker.associations(), boxes)
            gate = {k: b for k, b in original.items() if k not in result.withheld}
            missing = {t.id for t in tracks if t.confirmed and not t.observed}
            if (gate.keys() != result.observed.keys() or not result.predicted.keys() <= missing
                    or not result.withheld.keys() <= original.keys()):
                raise ValueError("Unexpected change of identity or observation status")
            _emit(files, "original", frame, original)
            _emit(files, "gate", frame, gate)
            _emit(files, "observed", frame, result.observed)
            _emit(files, "coverage", frame, result.observed | result.predicted)
            _emit(files, "bridged", frame, gate | result.predicted)
            totals["detections"] += len(rows)
            totals["original"] += len(original)
            actions = dict(result.withheld)
            actions.update({k: "corrected" for k, b in result.observed.items() if b != original[k]})
            actions.update(dict.fromkeys(result.predicted, "predicted"))
            for k, reason in actions.items():
                totals[reason] += 1
                decisions.write(json.dumps([frame, k, reason]) + "\n")

    return dict(frames=length, fps=fps, detections=totals.pop("detections", 0),
                detector_sha256=file_hash(detection_file), metadata_sha256=file_hash(metadata),
                labels_sha256=file_hash(directory / "gt/gt.txt"), decisions_sha256=file_hash(log),
                counts=dict(totals), output_sha256={k: file_hash(p) for k, p in paths.items()})


def local_failures(candidate, original):
    """Require per-video recall and identity stability, even when pooled metrics improve."""
    failures = []
    for name, old in original.items():
        new = candidate[name]
        if new["TP"] + new["FN"] != old["TP"] + old["FN"]:
            raise ValueError(f"Different ground truth for {name}")
        if name != "COMBINED_SEQ":
            for key in ("FN", "IDSW", "Frag"):
                if new[key] > old[key]:
                    failures.append(f"{name} increased {key}")
            if new["IDF1"] < old["IDF1"]:
                failures.append(f"{name} lower IDF1")
    old, new = original["COMBINED_SEQ"], candidate["COMBINED_SEQ"]
    if new["FP"] >= old["FP"]:
        failures.append("Pooled FP did not decrease")
    for key in ("IDF1", "HOTA"):
        if new[key] < old[key]:
            failures.append(f"Pooled {key} fell")
    return failures


def reference_failures(candidate, references):
    failures = []
    for name, ref in references.items():
        for field in ("FP", "IDSW"):
            if candidate[field] >= ref[field]:
                failures.append(f"Did not beat {name} on {field}")
        if candidate["FN"] > ref["FN"]:
            failures.append(f"Lower recall than {name}")
        for field in ("IDF1", "HOTA"):
            if candidate[field] < ref[field]:
                failures.append(f"Lower {field} than {name}")
    return failures


def primary_references(group, sequences, original):
    """Reuse the two pinned comparisons only on identical inputs and original tracks."""
    dense = group == "dense"
    profile = "dense" if dense else "shared_motion"
    directory = Path(__file__).parent
    source = json.loads((directory / ("robustness_results.json" if dense else "video_results.json")).read_bytes())
    previous = json.loads((directory / f"{profile}_results.json").read_bytes())
    if source["commits"] != COMMITS or list(sequences) != list(previous["sequences"]):
        raise ValueError("Different references or sequence list")
    run = source["groups"]["mot20"] if dense else source
    for name, info in sequences.items():
        old = previous["sequences"][name]
        if info["output_sha256"]["original"] != old["output_sha256"][profile]:
            raise ValueError(f"Original tracker changed on {name}")
        for k in ("frames", "fps", "detections", "detector_sha256", "metadata_sha256", "labels_sha256"):
            if info[k] != old[k] or info[k] != run["sequences"][name][k]:
                raise ValueError(f"Input mismatch for {name} on {k}")
    for name, row in previous["scores"][profile].items():
        if any(original[name][k] != v for k, v in row.items()):
            raise ValueError(f"Scoring mismatch for {name}")
    return {k: (run["scores"][k]["COMBINED_SEQ"] if dense else run["combined"]["all_frcnn"][k])
            for k in REFERENCES}


def report(group, sequences, scores):
    if list(sequences) != GROUPS[group]:
        raise ValueError("Incomplete or reordered sequence list")
    if group in ("dense", "frcnn"):
        references = primary_references(group, sequences, scores["original"])
    else:
        references = {k: scores[k]["COMBINED_SEQ"] for k in REFERENCES}
    checks = {
        method: {
            "vs_original": local_failures(scores[method], scores["original"]),
            "vs_references": reference_failures(scores[method]["COMBINED_SEQ"], references),
        } for method in METHODS[1:]
    }
    return dict(
        group=group, split="train", python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        packages={k: version(k) for k in ("covryn", "trackeval", "numpy", "scipy")},
        lookahead=0, policy_sha256=file_hash(Path(support.__file__)),
        for_video=dict(unscored=True, dense=True) if group == "dense" else dict(shared_motion=True),
        score_input={"dense": "equal weights", "dpm": "sigmoid of signed margin"}.get(group, "as supplied"),
        references=dict(commits=COMMITS, pooled=references, archived=group in ("frcnn", "dense")),
        sequences=sequences, scores=scores, failures=checks,
    )


def write_report(result, destination):
    path = destination / (result["group"] + ".json")
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, scores in result["scores"].items():
        print(name, scores["COMBINED_SEQ"])
    print(f"Wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/evidence"))
    parser.add_argument("--method", choices=METHODS[1:], default="observed")
    parser.add_argument("--check", action="store_true", help="Check the chosen method against the original")
    parser.add_argument("--require-win", action="store_true", help="Additionally check both external references")
    args = parser.parse_args()
    group = args.group
    names = GROUPS[group]
    dense = group == "dense"
    root = args.data / ("MOT20Labels" if dense else "MOT17") / "train"
    destination = args.output / group
    if group in ("dense", "frcnn"):
        archive = "dense_results.json" if dense else "shared_motion_results.json"
        previous = json.loads(Path(__file__).with_name(archive).read_bytes())
        check_inputs(root, previous["sequences"], names)
    else:
        # Treat the archived runs as provenance checks, never as model inputs.
        archive = Path(__file__).with_name("evidence_results") / (group + ".json")
        check_inputs(root, json.loads(archive.read_bytes())["sequences"], names)
    sequences = {}
    for name in names:
        print(f"Replaying {name}", flush=True)
        sequences[name] = replay(root / name, destination, group)
    methods = list(METHODS) + (list(REFERENCES) if group in ("dpm", "sdp") else [])
    scores = evaluate(root, destination, names, methods, benchmark="MOT20" if dense else "MOT17",
                      include_tp=True, include_frag=True)
    result = report(group, sequences, scores)
    write_report(result, destination)
    checks = result["failures"][args.method]
    print(args.method, checks)
    problems = checks["vs_original"] + (checks["vs_references"] if args.require_win else [])
    if problems and (args.check or args.require_win):
        raise SystemExit(", ".join(problems))


if __name__ == "__main__":
    main()
