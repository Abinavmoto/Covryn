"""Prepare truck-only MOT inputs from Roberts and Golparvar-Fard, Mendeley Data v1.

Original data and annotations under CC BY 4.0. DOI 10.17632/fyw6ps2d2j.1.
Unpack Data.zip and Data/video_frames.zip. Keep the annotation ZIP as supplied.
The first 3,000 frames of the first three video folders in archive order are used.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import cv2
import numpy as np


COUNT = 3000
# Replay timing only. The distributed JPEGs contain no capture timestamps.
FPS = 30
WIDTH, HEIGHT = 480, 272
ANNOTATIONS = "c46f7253f0e1ae4d70001f3a30e6a60235b3c1cd0e907d5292e585e764e8406d"
IMAGES = {
    "104154": "ae8e7e0760edeee621285af00cad59babf18abe7936ec5047c07dada5e068a9d",
    "152129": "9a1432c4f29052c9b32cf78e99f4beaf3f93d13780dbc635dd66c44877920d53",
    "134516": "d4803612d1235c604d9de4babc60c70f830d7eb709a91231db0906cc62cdabfa",
}


def truck_labels(xml):
    """Convert VATIC zero-based frame and polygon coordinates to MOT xywh."""
    labels = {}
    for obj in ET.fromstring(xml).findall("object"):
        if obj.findtext("name") != "truck":
            continue
        identity = int(obj.findtext("id"))
        for polygon in obj.findall("polygon"):
            t = int(polygon.findtext("t"))
            if not 0 <= t < COUNT:
                continue
            points = [(int(p.findtext("x")), int(p.findtext("y"))) for p in polygon.findall("pt")]
            xs, ys = zip(*points, strict=True)
            x, y, right, bottom = min(xs), min(ys), max(xs), max(ys)
            if (not 0 <= x < right <= WIDTH or not 0 <= y < bottom <= HEIGHT
                    or identity < 1 or (t, identity) in labels):
                raise ValueError("Unexpected geometry or repeated truck ID within a frame")
            # One foreground category. The last column is a visibility placeholder.
            labels[t, identity] = f"{t+1},{identity},{x+1},{y+1},{right-x},{bottom-y},1,1,1\n"
    if not labels:
        raise ValueError("Missing truck labels")
    return "".join(labels[key] for key in sorted(labels)).encode("ascii")


def save(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Refusing to overwrite different data at {path}")
    else:
        path.write_bytes(raw)
    return sha256(raw).hexdigest()


def prepare(data, root):
    annotations = data / "DetectionTrackingAnnotations.zip"
    if sha256(annotations.read_bytes()).hexdigest() != ANNOTATIONS:
        raise ValueError("Expected original annotation archive")
    sequences = {}
    with ZipFile(annotations) as archive:
        for code, checksum in IMAGES.items():
            name = "earth" + code
            target = root / name
            (target / "img1").mkdir(parents=True, exist_ok=True)
            (target / "gt").mkdir(exist_ok=True)
            images = sha256()
            for t in range(COUNT):
                raw = (data / "frames_ce" / code / f"{code}_I{t:05d}.jpg").read_bytes()
                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if img is None or img.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError(f"Unexpected dimensions in {name} at frame {t}")
                images.update(raw)
                save(target / "img1" / f"{t+1:08d}.jpg", raw)
            if images.hexdigest() != checksum:
                raise ValueError(f"Different image data for {name}")
            info = (f"[Sequence]\nname={name}\nimDir=img1\nframeRate={FPS}\nseqLength={COUNT}\n"
                    f"imWidth={WIDTH}\nimHeight={HEIGHT}\nimExt=.jpg\n").encode("ascii")
            labels = truck_labels(archive.read(f"DetectionTrackingAnnotations/{code}.xml"))
            sequences[name] = dict(digits=8, width=WIDTH, height=HEIGHT, frames=COUNT,
                                   fps=FPS, jpeg_sha256=checksum,
                                   metadata_sha256=save(target / "seqinfo.ini", info),
                                   labels_sha256=save(target / "gt/gt.txt", labels))
    return {"sequences": sequences}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Unpacked Data directory")
    parser.add_argument("--root", required=True, type=Path, help="Target directory")
    args = parser.parse_args()
    print(json.dumps(prepare(args.data, args.root), indent=2))
