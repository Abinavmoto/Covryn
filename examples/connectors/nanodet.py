"""Run the pinned OpenCV Zoo NanoDet checkpoint on CPU and feed Covryn.

The connector accepts OpenCV BGR images and emits original-image pixel boxes.
Its model, preprocessing and class map are documented in README.md.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from .replay import SIZE, TRACKER, STAGES, make_tracker, track


MODEL_SHA256 = "4b82da9944b88577175ee23a459dce2e26e6e4be573def65b1055dc2d9720186"
MODEL_URL = (
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
    "models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx"
)
CLASSES = tuple((
    "person|bicycle|car|motorcycle|airplane|bus|train|truck|boat|traffic light|"
    "fire hydrant|stop sign|parking meter|bench|bird|cat|dog|horse|sheep|cow|"
    "elephant|bear|zebra|giraffe|backpack|umbrella|handbag|tie|suitcase|frisbee|"
    "skis|snowboard|sports ball|kite|baseball bat|baseball glove|skateboard|"
    "surfboard|tennis racket|bottle|wine glass|cup|fork|knife|spoon|bowl|"
    "banana|apple|sandwich|orange|broccoli|carrot|hot dog|pizza|donut|cake|"
    "chair|couch|potted plant|bed|dining table|toilet|tv|laptop|mouse|remote|"
    "keyboard|cell phone|microwave|oven|toaster|sink|refrigerator|book|clock|"
    "vase|scissors|teddy bear|hair drier|toothbrush"
).split("|"))
MEAN = np.array([103.53, 116.28, 123.675], dtype=np.float32)
STD = np.array([57.375, 57.12, 58.395], dtype=np.float32)


def download_model(path, url=MODEL_URL, sha256=MODEL_SHA256):
    """Explicit opt-in download. Verify before writing and never overwrite a file."""
    path = Path(path)
    with urlopen(url, timeout=60) as response:
        data = response.read(8 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError("Downloaded model failed its SHA-256 check")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(data)
    return path


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int

    def restore(self, boxes):
        """Undo integer-rounded resize and padding separately for each axis."""
        result = np.array(boxes, dtype=np.float64, copy=True)
        result[:, 0::2] = np.clip(
            (result[:, 0::2] - self.left) * (self.width / self.resized_width),
            0, self.width,
        )
        result[:, 1::2] = np.clip(
            (result[:, 1::2] - self.top) * (self.height / self.resized_height),
            0, self.height,
        )
        return result


def validate_image(image_bgr):
    if (image_bgr.dtype != np.uint8 or image_bgr.ndim != 3
            or image_bgr.shape[2] != 3 or not image_bgr.size):
        raise ValueError("Expected a nonempty uint8 BGR frame with three channels")


def preprocess(image_bgr):
    """Return an RGB NCHW float32 tensor and its exact source geometry."""
    validate_image(image_bgr)
    h, w = image_bgr.shape[:2]
    rw, rh = (max(1, SIZE * d // max(w, h)) for d in (w, h))
    left, top = (SIZE - rw) // 2, (SIZE - rh) // 2
    rgb = np.zeros((SIZE, SIZE, 3), dtype=np.uint8)
    rgb[top:top + rh, left:left + rw] = cv2.resize(
        image_bgr, (rw, rh), interpolation=cv2.INTER_LINEAR,
    )[:, :, ::-1]
    blob = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None]
    return np.ascontiguousarray(blob), Geometry(w, h, rw, rh, left, top)


def _nms(boxes, scores, classes, iou):
    """Greedy class-aware suppression. Equal scores keep original anchor order."""
    order = np.argsort(-scores, kind="stable")
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    while order.size:
        i = order[0]
        yield i
        rest = order[1:]
        start = np.maximum(boxes[i, :2], boxes[rest, :2])
        end = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        overlap = np.prod(np.maximum(0, end - start), axis=1)
        union = areas[i] + areas[rest] - overlap
        order = rest[(classes[rest] != classes[i]) | (overlap <= iou * union)]


def decode(outputs, geometry, threshold=0.10, iou=0.60, *, stats=None):
    """Decode the six raw outputs, independent of runtime tensor ordering."""
    if not 0 <= threshold <= 1 or not 0 <= iou <= 1:
        raise ValueError("Score and IoU thresholds must be in [0, 1]")
    strides = (8, 16, 32)
    expected = {(1, (SIZE // step) ** 2, channels)
                for step in strides for channels in (80, 32)}
    heads = {}
    for raw in outputs:
        if raw.shape not in expected or raw.shape in heads or not np.isfinite(raw).all():
            raise ValueError("Invalid NanoDet tensor shape, duplicate head or nonfinite values")
        heads[raw.shape] = raw[0]
    if heads.keys() != expected:
        raise ValueError("Missing NanoDet output head")
    groups = []
    for step in strides:
        side = SIZE // step
        probs = heads[1, side * side, 80]
        if probs.min() < 0 or probs.max() > 1:
            raise ValueError("Expected NanoDet class scores in [0, 1]")
        labels = probs.argmax(axis=1)
        scores = probs[np.arange(len(labels)), labels]
        valid = np.flatnonzero(scores >= threshold)
        if not valid.size:
            continue
        # Each edge's distance is the expected value over eight discrete bins.
        logits = heads[1, side * side, 32][valid].astype(np.float64).reshape(-1, 4, 8)
        mass = np.exp(logits - logits.max(axis=2, keepdims=True))
        distances = (mass @ np.arange(8)) * step / mass.sum(axis=2)
        xy = np.column_stack((valid % side, valid // side)) * step + (step - 1) / 2
        boxes = geometry.restore(np.column_stack((
            xy - distances[:, :2], xy + distances[:, 2:],
        )))
        keep = np.all(boxes[:, 2:] > boxes[:, :2], axis=1)
        groups.append((boxes[keep], scores[valid][keep], labels[valid][keep]))
    if not groups:
        return []
    boxes, scores, labels = (np.concatenate(parts) for parts in zip(*groups))
    return suppress(boxes, scores, labels, iou, stats)


def suppress(boxes, scores, labels, iou, stats):
    """Limit to the strongest survivors. Optionally count all capacity drops."""
    detections = []
    for index in _nms(boxes, scores, labels, iou):
        if len(detections) >= TRACKER["max_detections"]:
            if stats is None:
                break
            stats["capacity_drops"] = stats.get("capacity_drops", 0) + 1
            continue
        detections.append(dict(
            bbox=boxes[index].tolist(), confidence=float(scores[index]),
            class_id=int(labels[index]),
        ))
    return detections


class NanoDet:
    """Load a verified checkpoint once. Use one instance per inference worker."""

    def __init__(self, model, backend="onnxruntime", threads=1):
        path = Path(model)
        if hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("This decoder requires the pinned OpenCV Zoo NanoDet checkpoint")
        if threads <= 0:
            raise ValueError("threads must be positive")
        self.backend = backend
        if backend == "onnxruntime":
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.log_severity_level = 3
            self.net = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"],
            )
        elif backend == "opencv":
            # OpenCV thread settings are process-global. The CLI uses one worker.
            cv2.setNumThreads(threads)
            self.net = cv2.dnn.readNetFromONNX(str(path))
            self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            self.names = self.net.getUnconnectedOutLayersNames()
        else:
            raise ValueError("backend must be 'onnxruntime' or 'opencv'")

    def infer(self, blob):
        if self.backend == "onnxruntime":
            return self.net.run(None, {"input.1": blob})
        self.net.setInput(blob)
        return self.net.forward(self.names)

    def detect(self, image_bgr, threshold=0.10, *, stats=None):
        blob, geometry = preprocess(image_bgr)
        return decode(self.infer(blob), geometry, threshold=threshold, stats=stats)
