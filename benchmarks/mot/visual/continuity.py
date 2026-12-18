"""Causal appearance support for selected observed IDs in one video."""

import cv2
import numpy as np


def _hist(values, weights, *, circular=False):
    """Soft eight-bin histogram, plus a bin for absent colour or texture."""
    index = np.floor(values).astype(np.int32)
    upper = weights * (values - index)
    following = (index + 1) % 8 if circular else np.minimum(index + 1, 7)
    bins = np.bincount(index, weights - upper, minlength=8)
    bins += np.bincount(following, upper, minlength=8)
    return np.append(bins, (1.0 - weights).sum()) / len(values)


def _describe(image, box):
    """Extract one descriptor from the trimmed detection in BGR source pixels."""
    x, y, right, bottom = box
    dx, dy = (right - x) / 8.0, (bottom - y) / 16.0
    left, top = max(0, int(np.floor(x + dx))), max(0, int(np.floor(y + dy)))
    end = min(image.shape[1], int(np.ceil(right - dx)))
    base = min(image.shape[0], int(np.ceil(bottom - dy)))
    if end - left < 6 or base - top < 8:
        return None
    patch = cv2.resize(image[top:base, left:end], (16, 32), interpolation=cv2.INTER_AREA)
    if patch.std(axis=(0, 1)).max() < 5.0:
        return None

    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)
    # Treat opposite gradient signs as the same edge orientation.
    orientation = (np.arctan2(gy, gx).astype(float) * (8.0 / np.pi)) % 8.0
    texture = np.minimum(1.0, np.hypot(gx, gy).astype(float) / 128.0)
    bands = []
    for band in (slice(0, 16), slice(16, 32)):
        hue = hsv[band, :, 0].ravel() * (8.0 / 180.0)
        saturation = hsv[band, :, 1].ravel() / 255.0
        brightness = grey[band].ravel() * (7.0 / 255.0)
        bands.extend((
            0.20 * _hist(hue, saturation, circular=True),
            0.15 * _hist(brightness, np.ones_like(brightness)),
            0.15 * _hist(orientation[band].ravel(), texture[band].ravel(), circular=True),
        ))
    return np.concatenate(bands)


class Continuity:
    """One template per recently trusted ID, updated after scoring.

    Call exactly once per frame with just the selected confirmed observations.
    A missing score means insufficient evidence. Scores below threshold mean
    weak appearance agreement. A score is not a probability of correctness.
    """

    threshold = 0.55

    def __init__(self, fps):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive finite fps")
        self.max_age = 2.0 * fps
        self.templates = {}
        self.frame = 0

    def update(self, frame, image, rows):
        if frame <= self.frame:
            raise ValueError("Frames must advance")
        if len(rows) and image is None:
            raise ValueError("Selected observations require a BGR image")
        self.frame = frame
        self.templates = {key: state for key, state in self.templates.items()
                          if frame - state[0] <= self.max_age}
        scores = np.full(len(rows), np.nan)
        for i, row in enumerate(rows):
            key = int(row[1])
            current = _describe(image, row[8:12])
            if current is None:
                continue
            state = self.templates.get(key)
            if state is None:
                self.templates[key] = (frame, current)
                continue
            _, prior = state
            score = min(1.0, float(np.minimum(prior, current).sum()))
            scores[i] = score
            if score >= 0.8:
                self.templates[key] = (frame, prior + (current - prior) / 8.0)
        return scores
