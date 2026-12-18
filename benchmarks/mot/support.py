"""Causal output experiments for regular-rate pedestrian video.

Never feed any output back into association. Call once per frame, including
empty frames. Create a new instance for each video. Coordinates are xyxy.
"""

from dataclasses import dataclass
from statistics import median


def _iou(a, b):
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    if dx <= 0 or dy <= 0:
        return 0.0
    area = dx * dy
    return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area)


def _touches(box, width, height):
    return box[0], box[1], width - box[2], height - box[3]


def _alone(key, boxes):
    return all(_iou(boxes[key], b) == 0 for other, b in boxes.items() if other != key)


def _correct(filtered, raw, edges, typical, stable, confidence):
    """For scored full-body detections, restore one cropped side or adjust isolated boxes."""
    w, h = filtered[2] - filtered[0], filtered[3] - filtered[1]
    result = list(filtered)
    if len(edges) == 1 and typical is not None:
        side = edges[0]
        span, estimate = (w, h * typical) if side % 2 == 0 else (h, w / typical)
        extra = 0.5 * min(span, max(0.0, estimate - span))
        result[side] += -extra if side < 2 else extra
    elif not edges and stable:
        sizes = (raw[2] - raw[0], raw[3] - raw[1])
        clean = confidence >= 0.9 and all(
            max(a, b) <= 1.1 * min(a, b) for a, b in zip(sizes, (w, h))
        )
        for i, span in enumerate((w, h)):
            residual = (raw[i] + raw[i + 2] - filtered[i] - filtered[i + 2]) / 2
            if clean:
                result[i] += 0.25 * residual
                result[i + 2] += 0.25 * residual
            else:
                extra = 0.5 * min(abs(residual), 0.25 * span)
                result[i] -= extra
                result[i + 2] += extra
    return tuple(result)


@dataclass(frozen=True)
class Output:
    withheld: dict  # ID -> reason. A withheld observation is never a prediction.
    observed: dict  # ID -> box, based on an observation in this frame
    predicted: dict  # ID -> one-frame prediction, excluded from events


class Support:
    """Output-only policy. History is bounded by the recent stream, including gaps."""

    def __init__(self, width, height, fps, *, scored):
        self.width, self.height, self.fps = width, height, fps
        self.scored = scored
        self.frame = 0
        self.history = {}
        self.missed = set()
        self.returned = {}
        self.streak = {}

    def update(self, tracks, associations, boxes):
        self.frame += 1
        links = {a.track_id: a.detection_index for a in associations}
        current = {t.id: t for t in tracks if t.confirmed and t.observed}
        raw = {k: tuple(boxes[links[k]][:4]) for k in current}
        filtered = {k: tuple(t.bbox) for k, t in current.items()}
        edges, ratios, envelopes = {}, [], {}
        for k, b in filtered.items():
            m = raw[k]
            w, h = b[2] - b[0], b[3] - b[1]
            distances = _touches(m, self.width, self.height)
            edges[k] = tuple(i for i, d in enumerate(distances) if d <= 0.05 * (w, h)[i % 2])
            if not edges[k]:
                ratios.append(w / h)
            if self.scored:
                envelopes[k] = (min(b[0], m[0]), min(b[1], m[1]), max(b[2], m[2]), max(b[3], m[3]))
        typical = median(ratios) if len(ratios) >= 3 else None
        previous = self.history
        self.history = {}
        self.returned = {k: f for k, f in self.returned.items() if self.frame - f <= self.fps}
        self.streak = {k: min(3, self.streak.get(k, 0) + 1)
                       for k in envelopes if _alone(k, envelopes)}
        withheld, observed, predicted = {}, {}, {}
        for k, t in current.items():
            b, m = filtered[k], raw[k]
            history = previous.get(k, ())
            if k in self.missed:
                self.returned[k] = self.frame
            self.history[k] = (history + ((b, m, t.confidence),))[-3:]
            if self.scored:
                if (len(history) >= 2 and t.confidence < 0.5 and
                        t.confidence + history[-1][2] + history[-2][2] < 1.5 and
                        _iou(history[-1][0], m) < 0.5):
                    withheld[k] = "weak_and_displaced"
                    continue
                observed[k] = _correct(b, m, edges[k], typical, self.streak.get(k) == 3, t.confidence)
            else:
                x, y, r, bottom = m
                if ((r - x <= 3 and min(x, self.width - r) <= 1) or
                        (bottom - y <= 3 and min(y, self.height - bottom) <= 1)):
                    withheld[k] = "edge_sliver"
                    continue
                result = list(b)
                if edges[k]:
                    w, h = b[2] - b[0], b[3] - b[1]
                    isolated = _alone(k, filtered) and _alone(k, raw)
                    for i in edges[k]:
                        cropped = h > 3 * w if i % 2 == 0 else h < w
                        if isolated or cropped:
                            result[i] = m[i]
                observed[k] = tuple(result) if result[2] > result[0] and result[3] > result[1] else b

        self.missed = previous.keys() - current.keys()
        for t in tracks:
            if not t.confirmed or t.observed:
                continue
            history = previous.get(t.id, ())
            if len(history) < 3 or (not self.scored and t.id not in self.returned):
                continue
            b = tuple(t.bbox)
            w, h = b[2] - b[0], b[3] - b[1]
            distances = _touches(b, self.width, self.height)
            if any(d < 0.1 * span for d, span in zip(distances, (w, h, w, h))):
                continue
            if any(_iou(b, m) < (0.8 if self.scored else 0.7) for _, m, _ in history):
                continue
            if any(_iou(b, m) > 0 for m in boxes):
                continue
            if any(_iou(b, u.bbox) > 0 for u in tracks if u.confirmed and t.id != u.id):
                continue
            predicted[t.id] = b
        return Output(withheld, observed, predicted)
