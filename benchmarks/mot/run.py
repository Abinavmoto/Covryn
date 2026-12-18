"""Replay one MOT17 public detector stream through three trackers, then score it."""

import argparse
from configparser import ConfigParser
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

from covryn import MultiObjectTracker, TwoStageConfig
from covryn.replay import SIZE, STAGES, TRACKER

from .baselines import build_tracker
from .evaluate import evaluate
from .setup_baselines import COMMITS


SEQUENCES = [f"MOT17-{n:02d}-FRCNN" for n in (2, 4, 5, 9, 10, 11, 13)]
TRACKERS = ["covryn", "bytetrack", "ocsort", "ocsort_byte"]
# Keep the release replay settings and align the high score cut with both baselines.
STAGE_CONFIG = dict(STAGES, high_confidence_threshold=0.5, new_track_threshold=0.5)


def load_frames(path, length, *, margins=False):
    """Preserve file order within each frame, including ties in confidence."""
    groups = [[] for _ in range(length)]
    with path.open(newline="", encoding="utf-8") as source:
        for line, row in enumerate(csv.reader(source), 1):
            if len(row) != 7 and row[7:] != ["-1", "-1", "-1"]:
                raise ValueError(f"{path}:{line}: expected a MOT detection with optional -1 placeholders")
            frame = int(row[0])
            x, y, w, h, score = map(float, row[2:7])
            if margins and np.isfinite(score):
                # Monotone mapping for signed DPM margins. Zero maps to 0.5.
                z = np.exp(-abs(score))
                score = (1.0 if score >= 0 else z) / (1.0 + z)
            if not (1 <= frame <= length and w > 0 and h > 0 and 0 <= score <= 1
                    and np.isfinite([x, y, w, h]).all()):
                raise ValueError(f"{path}:{line}: invalid detection")
            # MOTChallenge uses one-based left/top. Extents are lengths.
            x, y = x - 1, y - 1
            groups[frame - 1].append((x, y, x + w, y + h, score))
    for group in groups:
        rows = np.array(group, dtype=np.float64).reshape(-1, 5)
        rows.flags.writeable = False
        yield rows


def covryn_tracker(fps, width, height):
    tracker = MultiObjectTracker(**TRACKER, two_stage=TwoStageConfig(**STAGE_CONFIG))
    scale = SIZE / max(width, height)
    return covryn_updates(tracker, fps, scale)


def covryn_updates(tracker, fps, scale):
    frame = 0

    def update(rows):
        nonlocal frame
        tracks = tracker.update(
            frame / fps, (rows[:, :4] * scale).tolist(),
            scores=rows[:, 4].tolist(), class_ids=[1] * len(rows),
        )
        frame += 1
        observed = [(*(v / scale for v in t.bbox), t.id)
                    for t in tracks if t.confirmed and t.observed]
        return np.asarray(observed, dtype=np.float64).reshape(-1, 5)

    return update


def write_frame(output, frame, tracks):
    """Require one finite, positive-area box per emitted ID in a frame."""
    seen = set()
    for left, top, right, bottom, identity in tracks:
        if not (np.isfinite([left, top, right, bottom, identity]).all()
                and left < right and top < bottom and identity > 0
                and int(identity) == identity and identity not in seen):
            raise ValueError(f"Invalid box or duplicate ID {identity} in frame {frame}")
        seen.add(identity)
        output.write(f"{frame},{int(identity)},{left+1:.6f},{top+1:.6f},"
                     f"{right-left:.6f},{bottom-top:.6f},1,-1,-1,-1\n")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def make_tracker(name, fps, width, height):
    if name == "covryn":
        return covryn_tracker(fps, width, height)
    return build_tracker(name, fps, width, height)


def replay(directory, output, *, trackers=TRACKERS, factory=make_tracker):
    parser = ConfigParser()
    metadata = directory / "seqinfo.ini"
    parser.read(metadata, encoding="utf-8")
    info = parser["Sequence"]
    length, fps, width, height = (info.getint(k) for k in ("seqLength", "frameRate", "imWidth", "imHeight"))
    if min(length, fps, width, height) <= 0 or info["name"] != directory.name:
        raise ValueError(f"Inconsistent sequence metadata in {metadata}")
    detections = directory / "det/det.txt"
    frames = list(load_frames(detections, length))
    hashes = {}
    for name in trackers:
        update = factory(name, fps, width, height)
        path = output / name / "data" / (directory.name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="ascii", newline="\n") as target:
            for frame, rows in enumerate(frames, 1):
                write_frame(target, frame, update(rows))
        hashes[name] = file_hash(path)
    return dict(frames=length, fps=fps, detections=sum(map(len, frames)),
                detector_sha256=file_hash(detections), metadata_sha256=file_hash(metadata),
                labels_sha256=file_hash(directory / "gt/gt.txt"), output_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/mot17"))
    args = parser.parse_args()
    sequences = {}
    for name in SEQUENCES:
        print(f"Replaying {name}", flush=True)
        sequences[name] = replay(args.data / name, args.output)
    scores = evaluate(args.data, args.output, SEQUENCES, TRACKERS)
    packages = ("covryn", "trackeval", "numpy", "scipy", "lap", "cython-bbox", "filterpy")
    report = dict(
        dataset="MOT17 train / FRCNN public detections", sequences=sequences,
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        packages={p: version(p) for p in packages}, commits=COMMITS,
        covryn=dict(reference_pixels=SIZE, tracker=TRACKER, two_stage=STAGE_CONFIG),
        scores=scores,
    )
    path = args.output / "results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, results in scores.items():
        print(name, results["COMBINED_SEQ"])
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
