"""Convert the first seven PersonPath22 train clips to a local MOT17-style split.

Use the official archives from https://github.com/amazon-science/tracking-dataset
(CC BY-NC 4.0). The publisher's S3 bucket is tracking-dataset-eccv-2022.
From dataset/raw_data/videos.zip extract uid_vid_00000.mp4 to uid_vid_00006.mp4
into --videos. Point --annotations at the anno_amodal_2022 directory extracted
from dataset/annotation/anno_amodal.zip. Output is --out/train and --out/manifest.json.
This extracts the annotated frames only. The nominal 5 Hz clock approximates
the small variations in the source frame intervals, including the final key.

Target rules follow Amazon Science's path-consistency repository at
f4b7d26d91bf06dab119e0b57373f54049913f86, src/utils/trackeval.py,
filter_personpath_gt. Retain sitting/standing people unless separately
excluded. Encode all excluded boxes as class 8 for TrackEval's standard
MOT17 one-to-one distractor handling. Their separate prediction cleanup
is not applied. These are local diagnostics, outside the official protocol.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import cv2

# Lexicographically first seven training files present in the publisher's
# core video archive. Chosen by split membership and filename alone.
CLIPS = tuple(f"uid_vid_{i:05d}.mp4" for i in range(7))
EXCLUDED = {
    "person_on_open_vehicle", "person_in_vehicle", "severly_occluded_person",
    "person_in_background", "reflection", "fully_occluded", "noise", "crowd",
    "ignore", "duplicate", "ambiguous",
}


def iou(box, other):
    x, y, w, h = box
    a, b, u, v = other
    area = max(0, min(x + w, a + u) - max(x, a)) * max(0, min(y + h, b + v) - max(y, b))
    return area / (w * h + u * v - area)


def write(path, raw):
    """Allow a repeat conversion only when the bytes agree."""
    if path.exists():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Existing file differs at {path}")
    else:
        path.write_bytes(raw)


def labels(data):
    """Return sorted zero-based source frame numbers and one-based MOT rows."""
    meta = data["metadata"]
    grouped = defaultdict(list)
    for row in data["entities"]:
        frame = row["blob"]["frame_idx"]
        # GluonCV time is in integer milliseconds. Check before re-indexing.
        if (not isinstance(frame, int) or not 0 <= frame < meta["number_of_frames"]
                or abs(row["time"] - 1000 * frame / meta["fps"]) > 1.000001
                or min(row["bb"][2:]) <= 0):
            raise ValueError("Invalid PersonPath22 frame, timestamp or box")
        grouped[frame].append(row)
    indices = sorted(grouped)
    # No interpolation or skipped, unlabelled time steps within the stream.
    if not indices or indices[0] != 0 or any(b - a > 5 for a, b in zip(indices, indices[1:])):
        raise ValueError("Unexpected keyframe schedule")
    identities = {}
    lines = []
    for t, frame in enumerate(indices, 1):
        rows = grouped[frame]
        if len({r["id"] for r in rows}) != len(rows):
            raise ValueError("Duplicate ground-truth ID on a keyframe")
        crowds = [r["bb"] for r in rows if "crowd" in r["labels"]]
        for row in rows:
            x, y, w, h = row["bb"]
            tags = set(row["labels"])
            target = ("person" in tags and tags.isdisjoint(EXCLUDED) and min(w, h) >= 20
                      and all(iou(row["bb"], c) < .95 for c in crowds))
            key = identities.setdefault(row["id"], len(identities) + 1)
            # GluonCV zero-based xywh becomes MOT one-based xywh. Preserve
            # amodal extents outside the image. No visibility fractions given.
            lines.append(f"{t},{key},{x + 1},{y + 1},{w},{h},1,{1 if target else 8},-1\n")
    return indices, "".join(lines).encode("ascii")


def prepare(video, annotation, root):
    name = "PP22-" + video.stem.removeprefix("uid_vid_")
    folder = root / name
    raw = annotation.read_bytes()
    data = json.loads(raw)
    meta = data["metadata"]
    width, height = (int(meta["resolution"][axis]) for axis in ("width", "height"))
    indices, gt = labels(data)
    (folder / "img1").mkdir(parents=True, exist_ok=True)
    (folder / "gt").mkdir(exist_ok=True)
    images = sha256()
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if (meta["data_path"] != video.name or not capture.isOpened()
                or abs(capture.get(cv2.CAP_PROP_FPS) - meta["fps"]) > .001
                or capture.get(cv2.CAP_PROP_FRAME_COUNT) != meta["number_of_frames"]):
            raise ValueError(f"Video metadata mismatch on {video}")
        offset = 0
        for t, index in enumerate(indices, 1):
            while offset < index:
                if not capture.grab():
                    raise ValueError(f"Short video {video}")
                offset += 1
            ok, frame = capture.read()
            offset += 1
            if not ok or frame.shape != (height, width, 3):
                raise ValueError(f"Invalid frame {index} on {video}")
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise ValueError(f"Could not encode frame {index} on {video}")
            write(folder / "img1" / f"{t:06d}.jpg", encoded.tobytes())
            images.update(encoded)
    finally:
        capture.release()

    info = (f"[Sequence]\nname={name}\nimDir=img1\nframeRate=5\nseqLength={len(indices)}\n"
            f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n").encode("ascii")
    write(folder / "seqinfo.ini", info)
    write(folder / "gt" / "gt.txt", gt)
    return dict(name=name, width=width, height=height, fps=5, frames=len(indices),
                jpeg_sha256=images.hexdigest(), labels_sha256=sha256(gt).hexdigest(),
                metadata_sha256=sha256(info).hexdigest(), source=video.name,
                video_sha256=sha256(video.read_bytes()).hexdigest(),
                annotation_sha256=sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sequences = {}
    for clip in CLIPS:
        record = prepare(args.videos / clip, args.annotations / (clip + ".json"), args.out / "train")
        sequences[record["name"]] = record
        print(record["name"], record["frames"], flush=True)
    manifest = dict(opencv=cv2.__version__, sequences=sequences)
    write(args.out / "manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("ascii"))
