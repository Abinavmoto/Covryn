"""Convert the downloaded Supervisely baggage masks into per-class MOT rows.

Only call after freezing predictions. The original model-assisted masks are
reference annotations, not manually verified instance ground truth.
"""

import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

import cv2
import numpy as np


CLIP_SHA256 = "875dd48861b86ed7a9d062a46179e279558352c14691e1a9aa1087aafd2d8dc9"
ANNOTATION_SHA256 = "3b735724ac3e71643da7ef81c2a91894ca3958e78d315ec842a820d2587c416b"
ARCHIVE_SHA256 = "2ecdb694db7174ada0571e96a16cd8b3024f20ee2428245e05d7d1a59a1f2772"
VIDEO_FRAMES = 1582
BAG_FRAMES = 1147
SIZE = (1920, 1080)
FPS = 60


def mask_box(bitmap, size=SIZE):
    """Tight, zero-based xyxy envelope with exclusive right and bottom."""
    png = zlib.decompress(base64.b64decode(bitmap["data"], validate=True))
    decoded = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.ndim != 3 or decoded.shape[2] != 4:
        raise ValueError("Expected a PNG with an alpha mask")
    x, y, width, height = cv2.boundingRect(decoded[:, :, 3])
    x += bitmap["origin"][0]
    y += bitmap["origin"][1]
    if not (0 <= x < x + width <= size[0] and 0 <= y < y + height <= size[1]):
        raise ValueError("Empty or out-of-frame mask")
    return x, y, x + width, y + height


def rows(document, category, frames):
    """Merge all mask fragments with the same object key within each frame."""
    if category not in ("man", "bag") or not 1 <= frames <= document["framesCount"]:
        raise ValueError("Invalid class or evaluation interval")
    size = document["size"]["width"], document["size"]["height"]
    classes = {obj["key"]: obj["classTitle"] for obj in document["objects"]}
    if len(classes) != len(document["objects"]):
        raise ValueError("Duplicate object keys")
    selected = [key for key, title in classes.items() if title == category]
    ids = {key: i for i, key in enumerate(selected, 1)}
    prev = 0
    for frame in sorted(document["frames"], key=lambda item: item["index"]):
        t = frame["index"] + 1
        if t > frames:
            break
        if t <= prev:
            raise ValueError("Repeated or invalid frame number")
        prev = t
        merged = {}
        for obj in frame["figures"]:
            key = obj["objectKey"]
            if classes[key] != category:
                continue
            if obj["geometryType"] != "bitmap":
                raise ValueError("Expected a bitmap figure")
            box = mask_box(obj["geometry"]["bitmap"], size)
            if key in merged:
                a, b, c, d = merged[key]
                box = min(a, box[0]), min(b, box[1]), max(c, box[2]), max(d, box[3])
            merged[key] = box
        for key in sorted(merged, key=ids.get):
            x, y, right, bottom = merged[key]
            # Each separate evaluation remaps its only class to MOT class 1.
            yield t, ids[key], x + 1, y + 1, right - x, bottom - y, 1, 1, 1


def convert(annotation, destination, category, frames):
    """Write a GT text file. The caller creates the sequence metadata."""
    raw = Path(annotation).read_bytes()
    if sha256(raw).hexdigest() != ANNOTATION_SHA256:
        raise ValueError("Expected the Supervisely v1.0.0 conveyor annotation")
    doc = json.loads(raw)
    if doc["framesCount"] != VIDEO_FRAMES or (doc["size"]["width"], doc["size"]["height"]) != SIZE:
        raise ValueError("Unexpected conveyor metadata")
    text = "".join(",".join(map(str, row)) + "\n" for row in rows(doc, category, frames))
    data = text.encode("ascii")
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return sha256(data).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--category", choices=("bag", "man"), required=True)
    parser.add_argument("--frames", type=int)
    args = parser.parse_args()
    default = BAG_FRAMES if args.category == "bag" else VIDEO_FRAMES
    length = default if args.frames is None else args.frames
    print(convert(args.annotation, args.destination, args.category, length))
