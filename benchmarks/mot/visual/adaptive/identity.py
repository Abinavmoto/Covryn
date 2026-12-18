"""Causal color and texture evidence for an observed ID after a gap."""

import cv2
import numpy as np


DIM = 24


def describe(image, rows):
    """Three inner body bands, eight values each. All zeros mean no usable crop.

    Sample the current detector box (zero-based xyxy), not a prediction.
    Require a fully visible core to avoid shifting the descriptor on clipping.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image")
    height, width = image.shape[:2]
    out = np.zeros((len(rows), DIM), dtype=np.float64)
    for i, (x, y, r, b) in enumerate(rows[:, 8:12]):
        w, h = r - x, b - y
        if not (w >= 10 and h >= 24 and x + .2 * w >= 0 and r - .2 * w <= width
                and y + .14 * h >= 0 and b - .11 * h <= height):
            continue
        patch = image[round(y + .14 * h):round(b - .11 * h),
                      round(x + .2 * w):round(r - .2 * w)]
        bands = cv2.resize(patch, (12, 30), interpolation=cv2.INTER_AREA).reshape(3, 10, 12, 3)
        pixels = bands.reshape(3, -1, 3)
        values = out[i].reshape(3, 8)
        values[:, :3] = np.median(pixels, axis=1)
        values[:, 3:6] = pixels.mean(axis=1)
        gray = bands.mean(axis=-1)
        values[:, 6] = gray.std(axis=(1, 2))
        # Offset by one so even a black crop differs from an unavailable crop.
        values[:, 7] = 1 + np.abs(np.diff(gray, axis=2)).mean(axis=(1, 2))
    return out


def distance(a, b):
    """One robust color/texture distance per band, in pixel intensity units."""
    delta = np.abs(a - b).reshape(-1, 3, 8)
    return (.5 * delta[:, :, :3].mean(axis=2)
            + .5 * delta[:, :, 3:6].mean(axis=2)
            + .25 * delta[:, :, 6:].mean(axis=2))


class Identity:
    """Check only the first observation after a gap against past observations."""

    def __init__(self, width, height, fps):
        self.memory = max(1, round(2.5 * fps))
        self.grace = max(1, round(.2 * fps))
        self.frame = 0
        self.history = {}

    def update(self, rows, risk, zoom, other, features):
        if features.shape != (len(rows), DIM):
            raise ValueError("Expected one descriptor per observation")
        self.frame += 1
        self.history = {k: value for k, value in self.history.items()
                        if self.frame - value[0] <= self.memory}
        keep = np.ones(len(rows), dtype=bool)
        self.agreement = np.zeros(len(rows), dtype=bool)
        for j, (row, feature) in enumerate(zip(rows, features, strict=True)):
            k = row[1]
            last, gallery = self.history.get(k, (self.frame, ()))
            valid = np.isfinite(feature).all() and feature[7] > 0
            blank = self.frame - last - 1
            if valid and blank > 0 and len(gallery) >= 3:
                # A disagreement in one body band can be an occluder. Require
                # two bands to disagree in every recent reference observation.
                mismatch = distance(np.asarray(gallery), feature)
                self.agreement[j] = np.median(mismatch) <= 15.
                if blank >= self.grace:
                    keep[j] = not np.all(np.median(mismatch, axis=1) > 30.)
            # Never compare across two interruptions or retain stale pixels.
            if blank > 0 or not valid:
                gallery = ()
            if valid:
                gallery = (*gallery[-4:], feature.copy())
            self.history[k] = self.frame, gallery
        return keep
