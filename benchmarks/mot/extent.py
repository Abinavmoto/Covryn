"""Experimental current-frame box estimates. Never update the tracker with these."""

from collections import defaultdict
from math import isfinite
from statistics import median


def _overlap(a, b):
    return (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def _size(box):
    w, h = box[2] - box[0], box[3] - box[1]
    if not (0 < w and 0 < h and isfinite(w) and isfinite(h)):
        raise ValueError("Expected finite positive-area boxes")
    return w, h


def _isolated(key, pairs):
    # Either representation can expose a competing object.
    a, b = pairs[key]
    return not any(_overlap(a, x) or _overlap(b, y)
                   for other, (x, y) in pairs.items() if other != key)


def estimate(tracks, associations, detections, *, width, height, extent, scored):
    """Return a separate box by ID for each confirmed observation.

    Pass one update, its exact associations and the original xyxy detections
    in source pixels. Choose 'full' to estimate the entire object's extent
    for classes with similar shapes or 'visible' for cropped detections.
    The scored option enables a small centre correction on isolated boxes.
    No history, image, dataset identifier or label is an input.
    """
    if extent not in ("full", "visible") or type(scored) is not bool:
        raise ValueError("Choose full or visible extent and a boolean scored flag")
    if not all(type(n) is int and n > 0 for n in (width, height)):
        raise ValueError("Expected positive integer image dimensions")

    links = {a.track_id: a.detection_index for a in associations}
    emitted = [t for t in tracks if t.confirmed and t.observed]
    pairs, sides = {}, {}
    ratios = defaultdict(list)
    for track in emitted:
        key = track.id
        box = tuple(track.bbox)
        measured = tuple(map(float, detections[links[key]][:4]))
        pairs[key] = box, measured
        w, h = _size(box)
        _size(measured)
        left, top, right, bottom = measured
        margins = (left, top, width - right, height - bottom)
        # A measurement already outside the image supplies no clipping cue.
        if min(margins) < 0:
            sides[key] = None
            continue
        sides[key] = tuple(i for i, (d, span) in enumerate(zip(margins, (w, h, w, h)))
                           if d <= 0.05 * span)
        if not sides[key]:
            ratios[track.class_id].append(w / h)

    typical = {cls: median(values) for cls, values in ratios.items() if len(values) >= 3}
    result = {}
    for track in emitted:
        key = track.id
        box, measured = pairs[key]
        edges = sides[key]
        result[key] = box
        if edges is None:
            continue
        w, h = _size(box)
        proposed = list(box)
        if edges:
            if extent == "visible":
                if not _isolated(key, pairs):
                    continue
                for i in edges:
                    proposed[i] = measured[i]
            else:
                ratio = typical.get(track.class_id)
                if len(edges) != 1 or not ratio:
                    continue
                # Keep the interior edge fixed. Move halfway toward the
                # peer estimate, adding at most half of the present span.
                i = edges[0]
                span, expected = (w, h * ratio) if i % 2 == 0 else (h, w / ratio)
                extra = 0.5 * min(span, max(0., expected - span))
                proposed[i] += -extra if i < 2 else extra
        elif scored and track.confidence >= 0.9:
            dw, dh = _size(measured)
            if (max(w, dw) > 1.1 * min(w, dw) or max(h, dh) > 1.1 * min(h, dh)
                    or not _isolated(key, pairs)):
                continue
            # Shift a quarter of the centre residual without resizing.
            for i in (0, 1):
                delta = 0.25 * (measured[i] - box[i] + 0.5 * ((dw, dh)[i] - (w, h)[i]))
                proposed[i] += delta
                proposed[i + 2] += delta
        if (all(map(isfinite, proposed)) and proposed[2] > proposed[0]
                and proposed[3] > proposed[1]):
            result[key] = tuple(proposed)
    return result
