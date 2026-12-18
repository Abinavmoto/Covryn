"""Evaluate four-frame box refinement against byte-verified online tracks."""

import argparse
from configparser import ConfigParser
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from covryn import MultiObjectTracker, refinement

from .dense import check_inputs
from .evaluate import evaluate
from .run import SEQUENCES, file_hash, load_frames, write_frame
from .video import SPLITS


GROUPS = {
    "frcnn": ("shared_motion_results.json", "shared_motion", SEQUENCES),
    "dense": ("dense_results.json", "dense", SPLITS["mot20"]),
    "sdp_extra": ("shared_motion_sdp_extra_results.json", "shared_motion",
                  [s.replace("FRCNN", "SDP") for s in SPLITS["development"]]),
    "sdp": ("shared_motion_sdp_results.json", "shared_motion", SPLITS["alternate_detector"]),
}


def replay(directory, output, reference, profile, options, *, guard=True):
    config = ConfigParser()
    config.read(directory / "seqinfo.ini", encoding="utf-8")
    info = config["Sequence"]
    length, fps = info.getint("seqLength"), info.getint("frameRate")
    if (length, fps, info["name"]) != (reference["frames"], reference["fps"], directory.name):
        raise ValueError(f"Changed metadata for {directory.name}")
    tracker = MultiObjectTracker.for_video(
        width=info.getint("imWidth"), height=info.getint("imHeight"), fps=fps, **options,
    )
    paths = {key: output / key / "data" / (directory.name + ".txt") for key in (profile, "refined")}
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    detections = 0

    def stream(online):
        nonlocal detections
        for frame, rows in enumerate(load_frames(directory / "det/det.txt", length), 1):
            detections += len(rows)
            timestamp = (frame - 1) / fps
            tracks = tracker.update(
                timestamp, rows[:, :4].tolist(), scores=rows[:, 4].tolist(), class_ids=[1] * len(rows),
            )
            links = {a.track_id: a.detection_index for a in tracker.associations()}
            emitted = {t.id: (t.bbox, tuple(rows[links[t.id], :4]))
                       for t in tracks if t.confirmed and t.observed}
            write_frame(online, frame, ((*box, i) for i, (box, _) in emitted.items()))
            yield timestamp, emitted, (frame, tuple(emitted))

    identities = sha256()
    counts = [0] * (refinement.LOOKAHEAD + 1)
    frames = 0
    with (paths[profile].open("w", encoding="ascii", newline="\n") as online,
          paths["refined"].open("w", encoding="ascii", newline="\n") as target):
        size = (info.getint("imWidth"), info.getint("imHeight")) if guard else None
        result = refinement.refine_frames(stream(online), fps=fps, profile=profile, frame_size=size)
        for frames, ((frame, ids), boxes) in enumerate(result, 1):
            if frame != frames or tuple(boxes) != ids:
                raise ValueError(f"Changed frame or track IDs in {directory.name} frame {frame}")
            for i, (_, used) in boxes.items():
                identities.update(f"{frame},{i}\n".encode("ascii"))
                counts[used] += 1
            write_frame(target, frame, ((*box, i) for i, (box, _) in boxes.items()))
    if frames != length or detections != reference["detections"]:
        raise ValueError(f"Changed frame or detection count for {directory.name}")
    hashes = {key: file_hash(path) for key, path in paths.items()}
    if hashes[profile] != reference["output_sha256"][profile]:
        raise ValueError(f"Online baseline changed for {directory.name}")
    return dict(reference, output_sha256=hashes, frame_id_sha256=identities.hexdigest(),
                emitted=sum(counts), rows_by_future_frames=counts)


def check_target(scores, baseline):
    for name, old in baseline.items():
        new = scores[name]
        if new["TP"] + new["FN"] != old["TP"] + old["FN"]:
            raise ValueError(f"Evaluated ground truth changed for {name}")
        if new["TP"] < old["TP"]:
            raise ValueError(f"Recall fell on {name}")
    new, old = scores["COMBINED_SEQ"], baseline["COMBINED_SEQ"]
    if new["FP"] >= old["FP"]:
        raise ValueError("Expected fewer pooled false positives")
    if new["IDSW"] > old["IDSW"]:
        raise ValueError("Pooled ID switches increased")
    for key in ("IDF1", "HOTA"):
        if new[key] < old[key]:
            raise ValueError(f"Pooled {key} fell")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="frcnn")
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--unguarded", action="store_true",
                        help="Control experiment including potentially truncated boxes")
    parser.add_argument("--check", action="store_true",
                        help="Require fewer pooled FP, no more pooled IDSW and no drop in per-video TP or pooled IDF1/HOTA")
    args = parser.parse_args()
    if args.output is None:
        folder = "refinement-unguarded" if args.unguarded else "refinement"
        args.output = Path("benchmark-output") / folder
    archive, profile, names = GROUPS[args.group]
    source = Path(__file__).with_name(archive).read_bytes()
    previous = json.loads(source)
    root, benchmark = (args.mot20, "MOT20") if args.group == "dense" else (args.data, "MOT17")
    check_inputs(root, previous["sequences"], names)
    sequences = {}
    for name, reference in previous["sequences"].items():
        print(f"Replaying {name}", flush=True)
        sequences[name] = replay(root / name, args.output, reference, profile, previous["for_video"],
                                 guard=not args.unguarded)
    scores = evaluate(root, args.output, names, ["refined"], benchmark=benchmark, include_tp=True)
    baseline = previous["scores"][profile]
    report = dict(
        dataset=previous["dataset"], group=args.group, python=platform.python_version(),
        platform=f"{platform.system()} {platform.machine()}",
        packages={key: version(key) for key in ("covryn", "trackeval", "numpy", "scipy")},
        baseline=dict(file=archive, sha256=sha256(source).hexdigest(), tracker=profile),
        for_video=previous["for_video"],
        refinement=dict(profile=profile, boundary_guard=not args.unguarded, lookahead=refinement.LOOKAHEAD,
                        source_sha256=file_hash(Path(refinement.__file__))),
        sequences=sequences, scores=scores,
    )
    path = args.output / f"{args.group}_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Archived", profile, baseline["COMBINED_SEQ"])
    print("Refined", scores["refined"]["COMBINED_SEQ"])
    print(f"Wrote {path}")
    if args.check:
        check_target(scores["refined"], baseline)
        print("False positive, recall and identity targets met")


if __name__ == "__main__":
    main()
