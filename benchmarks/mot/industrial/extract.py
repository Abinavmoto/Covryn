"""Generate one detector stream, without reading annotations."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano

from ..run import file_hash

OUT = Path("benchmark-output/industrial")


def extract(video, model, classes, limit=None):
    detector = YoloXNano(model)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open {video}")
    width, height, fps = (cap.get(key) for key in (
        cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    data = []
    count = 0
    while limit is None or count < limit:
        ok, image = cap.read()
        if not ok:
            break
        count += 1
        if image.shape != (height, width, 3):
            raise ValueError("Video dimensions changed")
        for det in detector.detect(image, threshold=.10):
            if det["class_id"] in classes:
                data.append((count, det["class_id"], *det["bbox"], det["confidence"]))
    cap.release()
    if count < 1 or (limit is not None and count < limit):
        raise ValueError("Incomplete stream")
    return np.asarray(data, dtype="<f8").reshape(-1, 7), (int(width), int(height), fps, count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--classes", nargs="+", type=int, required=True)
    parser.add_argument("--model", type=Path, default=Path("benchmark-output/visual/models/yolox_nano.onnx"))
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data, spec = extract(args.video, args.model, args.classes)
    prefix = min(120, spec[3])
    early, _ = extract(args.video, args.model, args.classes, prefix)
    if not np.array_equal(early, data[data[:, 0] <= prefix]):
        raise ValueError("Cold start detections differ")
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / (args.video.stem + ".npy")
    np.save(target, data, allow_pickle=False)
    print(args.video.name, spec, file_hash(args.video), file_hash(target))
