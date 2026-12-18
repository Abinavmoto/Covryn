"""Rebuild verified observations for the three camera experiments.

Each policy processes a single update. A cache avoids repeating the Rust
tracker during cross-validation. No labels are stored in its feature rows.
"""

import argparse
from configparser import ConfigParser
import json
from pathlib import Path

import numpy as np
from covryn import MultiObjectTracker

from ..dense import check_inputs
from ..evidence import GROUPS
from ..run import file_hash, load_frames, write_frame
from ..video import SPLITS

DEV = SPLITS["development"] + SPLITS["mot20"][:3]
DEFAULT = Path("benchmark-output/trials")
ARCHIVES = Path(__file__).resolve().parents[1] / "evidence_results"


def archive(group):
    return json.loads((ARCHIVES / f"{group}.json").read_bytes())


def source(data, group):
    return data / ("MOT20Labels" if group == "dense" else "MOT17") / "train"


def frames(rows, length):
    """Yield confirmed observed rows in source-frame order, including empty updates."""
    return np.split(rows, np.searchsorted(rows[:, 0], np.arange(2, length + 1)))


def load(cache, name):
    """Return width, height, fps, and a read-only array of observed features."""
    record = json.loads((cache / (name + ".json")).read_bytes())
    path = cache / (name + ".npy")
    if file_hash(path) != record["sha256"]:
        raise ValueError(f"Cache mismatch on {name}")
    return record["width"], record["height"], record["fps"], np.load(path, mmap_mode="r")


def prepare(root, cache, group, name, reference):
    """Recreate #12 exactly, retaining detector links for each observed ID."""
    seq = root / name
    config = ConfigParser()
    config.read(seq / "seqinfo.ini", encoding="utf-8")
    info = config["Sequence"]
    w, h, fps, length = (info.getint(k) for k in ("imWidth", "imHeight", "frameRate", "seqLength"))
    if info["name"] != name or (fps, length) != (reference["fps"], reference["frames"]):
        raise ValueError(f"Metadata changed for {name}")
    dense = group == "dense"
    tracker = MultiObjectTracker.for_video(width=w, height=h, fps=fps, dense=dense,
                                           unscored=dense, shared_motion=not dense)
    target = cache / "original" / "data" / (name + ".txt")
    target.parent.mkdir(parents=True, exist_ok=True)
    count = reference["counts"]["original"]
    features = np.empty((count, 13), dtype=np.float64)
    offset = 0
    with target.open("w", encoding="ascii", newline="\n") as out:
        iterator = load_frames(seq / "det/det.txt", length, margins=group == "dpm")
        for frame, rows in enumerate(iterator, 1):
            boxes = rows[:, :4].tolist()
            tracks = tracker.update((frame - 1) / fps, boxes, scores=rows[:, 4].tolist(),
                                    class_ids=[1] * len(rows))
            links = {a.track_id: a.detection_index for a in tracker.associations()}
            current = [t for t in tracks if t.confirmed and t.observed]
            write_frame(out, frame, ((*t.bbox, t.id) for t in current))
            for t in current:
                # frame, ID, filtered xyxy, observed, score, measured xyxy, age in frames
                features[offset] = (frame, t.id, *t.bbox, 1, t.confidence,
                                    *boxes[links[t.id]], round(t.age_s * fps) + 1)
                offset += 1
    if offset != count or file_hash(target) != reference["output_sha256"]["original"]:
        raise ValueError(f"Original trajectory changed for {name}")
    path = cache / (name + ".npy")
    np.save(path, features)
    meta = dict(width=w, height=h, fps=fps, frames=length, sha256=file_hash(path))
    (cache / (name + ".json")).write_text(json.dumps(meta) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--group", choices=GROUPS, action="append")
    args = parser.parse_args()
    for group in args.group or GROUPS:
        run = archive(group)
        root = source(args.data, group)
        check_inputs(root, run["sequences"], GROUPS[group])
        for name, reference in run["sequences"].items():
            prepare(root, args.cache, group, name, reference)
            print("Verified", name, flush=True)


if __name__ == "__main__":
    main()
