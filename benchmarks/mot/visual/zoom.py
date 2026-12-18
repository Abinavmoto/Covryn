"""Look for an independent person box near a selected raw measurement."""

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano


def overlap(a, b):
    wh = np.maximum(0., np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    area = wh.prod()
    return area / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - area)


class Zoom:
    """Eight 104 by 208 cells per 416-square image. Never batch across time."""

    threshold = .10

    def __init__(self, model):
        self.detector = YoloXNano(model)

    def update(self, image, rows):
        # Output support and optional proposed box in original pixel coordinates.
        out = np.full((len(rows), 5), np.nan)
        for start in range(0, len(rows), 8):
            canvas = np.full((416, 416, 3), 114, np.uint8)
            transforms = {}
            for slot, row in enumerate(rows[start:start+8]):
                left, top, right, bottom = row[8:12]
                w, h = right-left, bottom-top
                if w < 6 or h < 12:
                    continue
                scale = min(64/w, 128/h)
                x, y = (slot % 4)*104, (slot // 4)*208
                dx, dy = 52 - scale*(left+right)/2, 104 - scale*(top+bottom)/2
                transforms[slot] = scale, np.tile([x+dx, y+dy], 2)
                canvas[y:y+208, x:x+104] = cv2.warpAffine(
                    image, np.array([[scale, 0., dx], [0., scale, dy]]), (104, 208),
                    flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
                out[start+slot, 0] = 0.
            if not transforms:
                continue
            for det in self.detector.detect(canvas, threshold=.02):
                if det["class_id"] != 0:
                    continue
                box = np.asarray(det["bbox"])
                x, y = (box[:2] + box[2:]) / 2
                slot = int(x // 104) + 4 * int(y // 208)
                if slot not in transforms:
                    continue
                scale, shift = transforms[slot]
                source = (box - shift) / scale
                i = start + slot
                # A prediction spanning adjacent cells cannot serve as evidence.
                origin = np.array([(slot % 4)*104, (slot // 4)*208])
                if (np.any(box[:2] < origin) or np.any(box[2:] > origin + [104, 208])
                        or overlap(rows[i, 8:12], source) < .30):
                    continue
                if det["confidence"] > out[i, 0]:
                    out[i] = [det["confidence"], *source]
        return out
