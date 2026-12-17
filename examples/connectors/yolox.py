"""CPU inference with the pinned YOLOX-Nano 0.1.1rc0 ONNX export."""

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .nanodet import SIZE, suppress, validate_image


YOLOX_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
    "0.1.1rc0/yolox_nano.onnx"
)
YOLOX_SHA = "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"


class YoloXNano:
    """YOLOX 0.1.1rc0 ONNX export with the same filtering policy as NanoDet."""

    def __init__(self, path):
        import onnxruntime as ort

        path = Path(path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != YOLOX_SHA:
            raise ValueError("Unexpected YOLOX-Nano checkpoint")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.net = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        grids = []
        for step in (8, 16, 32):
            y, x = np.indices((SIZE // step,) * 2)
            grids.append(np.stack((x, y, np.full_like(x, step)), axis=-1).reshape(-1, 3))
        self.grid = np.vstack(grids).astype(np.float32)

    def detect(self, image, threshold=0.1, *, stats=None):
        if not 0 <= threshold <= 1:
            raise ValueError("Expected score threshold in [0, 1]")
        validate_image(image)
        h, w = image.shape[:2]
        rw, rh = (max(1, SIZE * d // max(w, h)) for d in (w, h))
        tile = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        tile[:rh, :rw] = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_LINEAR)
        blob = np.ascontiguousarray(tile.transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.net.run(None, {"images": blob})[0][0]
        if out.shape != (len(self.grid), 85) or not np.isfinite(out).all():
            raise ValueError("Invalid YOLOX-Nano output")
        labels = out[:, 5:].argmax(axis=1)
        scores = out[:, 4] * out[np.arange(len(out)), labels + 5]
        use = scores >= threshold
        offsets, step = self.grid[use, :2], self.grid[use, 2:]
        centers = (out[use, :2] + offsets) * step
        half = np.exp(out[use, 2:4]) * step / 2
        boxes = np.column_stack((centers - half, centers + half))
        boxes = np.clip(boxes * [w / rw, h / rh, w / rw, h / rh], 0, [w, h, w, h])
        valid = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
        boxes, scores, labels = boxes[valid], scores[use][valid], labels[use][valid]
        return suppress(boxes, scores, labels, 0.60, stats)
