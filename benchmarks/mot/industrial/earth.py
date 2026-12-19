"""Extract truck detections on preselected construction sequences."""

import argparse
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano

from ..run import file_hash
from .extract import OUT


def extract(folder, model, count):
    detector = YoloXNano(model)
    data, images = [], sha256()
    for t in range(1, count + 1):
        raw = (folder / "img1" / f"{t:08d}.jpg").read_bytes()
        images.update(raw)
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img.shape != (272, 480, 3):
            raise ValueError("Wrong image size")
        for obj in detector.detect(img, threshold=.10):
            if obj["class_id"] == 7:
                data.append((t, 7, *obj["bbox"], obj["confidence"]))
    return np.asarray(data, dtype="<f8").reshape(-1, 7), images.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, default=Path("benchmark-output/visual/models/yolox_nano.onnx"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data, checksum = extract(args.folder, args.model, 3000)
    short, _ = extract(args.folder, args.model, 120)
    if not np.array_equal(short, data[data[:, 0] <= 120]):
        raise ValueError("Cold start detections differ")
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / (args.folder.name + ".npy")
    np.save(target, data, allow_pickle=False)
    print(args.folder.name, checksum, file_hash(target))
