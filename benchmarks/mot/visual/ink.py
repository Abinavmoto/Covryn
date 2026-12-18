"""Can the scenery outside a detection explain away its former subject?"""

from math import ceil, floor

import cv2
import numpy as np


# A 12-column crop spans the measured box and a quarter width on each side.
# Columns 0:2 and 10:12 witness the exterior. Interpolate through centres 3:9.
_WEIGHTS = np.arange(5, 16, 2, dtype=np.float32)[None, :, None] / 20.


def _signature(image, box):
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    height, width = image.shape[:2]
    if not (w >= 12 and h >= 20 and x >= w / 4 and right + w / 4 <= width
            and y >= 0 and bottom <= height):
        return None
    # Ignore top and bottom tenths. Work from measurements, not predictions.
    crop = image[ceil(y + .1*h):floor(bottom - .1*h), floor(x - w/4):ceil(right + w/4)]
    strip = cv2.resize(crop, (12, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
    sides = np.stack((strip[:, :2].mean(axis=1), strip[:, -2:].mean(axis=1)), axis=1)
    background = sides[:, :1] * (1. - _WEIGHTS) + sides[:, 1:] * _WEIGHTS
    ink = float(np.abs(strip[:, 3:9] - background).mean())
    return ink, sides


class Ink:
    """Causal disappearance test. Create one instance per camera session.

    Only compare to an earlier distinctive same-ID observation in the last
    second with similar surroundings. Store two 12-row exterior strips and
    a scalar contrast per witness. The support ratio is not a probability.
    """

    threshold = .25

    def __init__(self, fps):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive finite fps")
        self.fps = fps
        self.last = 0
        self.witness = {}

    def update(self, frame, image, rows):
        if frame <= self.last:
            raise ValueError("Frame numbers must increase")
        if len(rows) and image is None:
            raise ValueError("Selected rows require a frame")
        self.last = frame
        self.witness = {k: v for k, v in self.witness.items() if frame - v[0] <= self.fps}
        result = np.full(len(rows), np.nan)
        for i, row in enumerate(rows):
            key = int(row[1])
            signature = _signature(image, row[8:12])
            if signature is None:
                continue
            ink, sides = signature
            previous = self.witness.get(key)
            if previous is not None:
                _, reference, exterior = previous
                if np.abs(exterior - sides).mean() <= 16:
                    # Weak only below both a quarter of previous contrast
                    # and 12 channel levels of mean absolute residual.
                    result[i] = min(1., ink / min(reference, 48.))
                else:
                    del self.witness[key]
            if ink >= 24:
                self.witness[key] = frame, ink, sides
        return result
