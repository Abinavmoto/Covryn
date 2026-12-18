"""Local motion from consecutive images. No future image is requested."""

from hashlib import sha256

import cv2
import numpy as np

from ...trials.streams import frames

# Five columns across the box, six rows down. Positions are relative to each box.
GRID = np.stack(np.meshgrid(np.linspace(.1, .9, 5), np.linspace(.1, .9, 6)), axis=-1)
OPTS = dict(winSize=(13, 13), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, .03))


class Flow:
    def __init__(self):
        self.last = None

    def update(self, gray, rows):
        """Half-resolution image, source coordinates. Return displacements in source pixels."""
        old, self.last = self.last, gray.copy()
        output = np.zeros((len(rows), *GRID.shape[:2], 3), dtype=np.float32)
        if old is None or not len(rows):
            return output
        boxes = rows[:, 2:6]
        sampling = boxes[:, None, None, :2] + GRID * (boxes[:, None, None, 2:] - boxes[:, None, None, :2])
        here = np.ascontiguousarray(sampling.reshape(-1, 2) * .5, dtype=np.float32)
        prev, ok1, _ = cv2.calcOpticalFlowPyrLK(gray, old, here, None, **OPTS)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(old, gray, prev, None, **OPTS)
        valid = (ok1.ravel() == 1) & (ok2.ravel() == 1) & (np.abs(here - back).max(axis=1) <= 1.)
        for points in (here, prev):
            valid &= np.all((points >= 0) & (points < gray.shape[::-1]), axis=1)
        result = output.reshape(-1, 3)
        result[valid, :2] = (here[valid] - prev[valid]) * 2
        result[valid, 2] = 1
        return output


def extract_flow(folder, spec, rows):
    cv2.setNumThreads(1)
    live = Flow()
    images = sha256()
    result = []
    for t, group in enumerate(frames(rows, spec["frames"]), 1):
        raw = (folder / "img1" / f"{t:08d}.jpg").read_bytes()
        images.update(raw)
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
        if gray is None or gray.shape != ((spec["height"]+1)//2, (spec["width"]+1)//2):
            raise ValueError("Unexpected image dimensions")
        result.append(live.update(gray, group))
    if images.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError("Different camera inputs")
    return np.concatenate(result)


def _median(block):
    samples = block.reshape(-1, 3)
    motion = samples[samples[:, 2] > 0, :2]
    return np.median(motion, axis=0) if len(motion) >= 5 else None


def independent(rows, flow):
    """Keep the candidate unless both halves move like different neighbours."""
    keep = np.ones(len(rows), dtype=bool)
    boxes = rows[:, 2:6]
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    x, y = ((boxes[:, 2:] + boxes[:, :2]) * .5).T
    age, score = rows[:, 12], rows[:, 7]
    for i in np.flatnonzero((score <= .50) & (width < .42 * height)):
        peers = ((score > .50) & (np.abs(y - y[i]) < .20 * height[i])
                 & (age > age[i]) & (width > width[i]))
        left = np.flatnonzero(peers & (x < x[i]) & (boxes[:, 2] > boxes[i, 0] + .15 * width[i]))
        right = np.flatnonzero(peers & (x > x[i]) & (boxes[:, 0] < boxes[i, 2] - .15 * width[i]))
        if not len(left) or not len(right):
            continue
        a = min(left, key=lambda j: (-x[j], rows[j, 1]))
        b = min(right, key=lambda j: (x[j], rows[j, 1]))
        samples = (_median(flow[a, :, 1:4]), _median(flow[i, :, :2]),
                   _median(flow[i, :, 3:]), _median(flow[b, :, 1:4]))
        if any(v is None for v in samples):
            continue
        u, p, q, v = samples
        distance = np.linalg.norm(u - v)
        mismatch = np.linalg.norm(u - p) + np.linalg.norm(v - q)
        tolerance = .003 * height[i]
        if mismatch < tolerance < distance:
            keep[i] = False
    return keep
