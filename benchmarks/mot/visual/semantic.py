"""Current-frame crop checks using independently trained pedestrian models.

Semantic(fps) uses the OpenCV default HOG SVM. Supplying the pinned NanoDet
checkpoint selects the COCO person detector on same-frame crop mosaics.
Both are optional CPU experiments. Scores express support, not probabilities.
"""

from hashlib import sha256

import numpy as np


HOG_SHA256 = "cb2198952eaa5bc7e43d950b9f2aa1966528063c7295c7262133e7fa0d3d564c"


def _visible(box, width, height):
    x, y, r, b = box
    w, h = r - x, b - y
    # At least one 8-pixel HOG cell across and one 16-pixel block vertically.
    if not np.isfinite(box).all() or w < 8 or h < 16:
        return False
    visible_w = max(0., min(width, r) - max(0., x))
    visible_h = max(0., min(height, b) - max(0., y))
    return visible_w * visible_h >= .5 * w * h


def _crop(image, box, width, height):
    """Preserve aspect ratio and leave context around the target."""
    import cv2

    x, y, r, b = box
    cx, cy = (x + r) / 2, (y + b) / 2
    scale = .75 * min(width / (r - x), height / (b - y))
    dx, dy = width / 2 - scale * cx, height / 2 - scale * cy
    # Source xyxy bounds are pixel edges. OpenCV samples at pixel centres.
    offset = .5 * (scale - 1)
    transform = np.array([[scale, 0., dx + offset], [0., scale, dy + offset]])
    patch = cv2.warpAffine(image, transform, (width, height), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    target = np.array([x * scale + dx, y * scale + dy, r * scale + dx, b * scale + dy])
    return patch, target


def _person_score(target, detections):
    left, top, right, bottom = target
    area = (right - left) * (bottom - top)
    best = 0.
    for d in detections:
        if d["class_id"] != 0:
            continue
        x, y, r, b = d["bbox"]
        overlap = (max(0., min(r, right) - max(x, left)) *
                   max(0., min(b, bottom) - max(y, top)))
        union = area + (r - x) * (b - y) - overlap
        if overlap >= .5 * union:
            best = max(best, d["confidence"])
    return best


class Semantic:
    """One current frame per call. Never read the original detector's score."""

    threshold = .5

    def __init__(self, fps, model=None):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive FPS")
        self.detector = None
        if model is not None:
            from examples.connectors.nanodet import NanoDet
            self.detector = NanoDet(model, threads=1)
            self.threshold = .10
        else:
            import cv2

            if not hasattr(cv2, "HOGDescriptor"):
                raise RuntimeError("OpenCV build lacks the default pedestrian HOG detector")
            coeff = cv2.HOGDescriptor.getDefaultPeopleDetector()
            if sha256(coeff.astype("<f4").tobytes()).hexdigest() != HOG_SHA256:
                raise ValueError("Unexpected OpenCV pedestrian SVM")
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(coeff)

    def update(self, frame, image, rows):
        """Return support in row order, with NaN for insufficient source evidence."""
        out = np.full(len(rows), np.nan)
        if not len(rows):
            return out
        if (image is None or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8 or not image.size):
            raise ValueError("Expected a nonempty BGR uint8 frame")
        height, width = image.shape[:2]
        if self.detector is None:
            for i, row in enumerate(rows):
                scores = []
                for box in (row[2:6], row[8:12]):
                    if _visible(box, width, height):
                        patch, _ = _crop(image, box, 64, 128)
                        _, margin = self.hog.detect(patch, hitThreshold=-1e6)
                        scores.append(float(margin[0]))
                if scores:
                    out[i] = 1. / (1. + np.exp(-max(scores)))
            return out
        # Eight 104x208 cells per 416x416 pass. Layout depends on current
        # geometry only. Adjacent cells can still affect convolution responses.
        boxes = rows[:, 2:6]
        valid = [i for i, b in enumerate(boxes) if _visible(b, width, height)]
        valid.sort(key=lambda i: tuple(boxes[i]))
        for start in range(0, len(valid), 8):
            tile = np.full((416, 416, 3), 114, np.uint8)
            targets = {}
            for slot, i in enumerate(valid[start:start + 8]):
                x, y = (slot % 4) * 104, (slot // 4) * 208
                patch, target = _crop(image, boxes[i], 104, 208)
                tile[y:y + 208, x:x + 104] = patch
                targets[i] = target + [x, y, x, y]
            detections = self.detector.detect(tile, threshold=self.threshold)
            for i, target in targets.items():
                out[i] = _person_score(target, detections)
        return out
