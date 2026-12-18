"""Optional four-frame localization refinement for recorded tracks.

The tracker runs once in arrival order. Only the separate replay boxes see
later observations. Never feed them into live decisions or association.
"""

from collections import deque
from math import isfinite, sqrt
from numbers import Real


LOOKAHEAD = 4


def _weights(profile):
    # Nominal steady-state approximation, in frame units with observation
    # variance normalized to one. Dense uses its 25 Hz reference cadence.
    # Shared motion has frame-normalized noise in the tracker itself.
    if profile == "dense":
        acceleration, jitter, size = 0.0001, 0.04, 0.1
    elif profile == "shared_motion":
        acceleration, jitter, size = 0.002, 0.1, 0.5
    else:
        raise ValueError("refinement requires the dense or shared_motion profile")

    # Posterior covariance of [center, velocity] at nominal cadence.
    # The two axes are independent. Iterate the scalar Riccati update.
    p, cross, v = 1.0, 0.0, 1.0
    for _ in range(256):
        a = p + 2 * cross + v + jitter + acceleration / 3
        b = cross + v + acceleration / 2
        p, cross, v = a / (1 + a), b / (1 + a), v + acceleration - b * b / (1 + a)

    # The residual is detection minus *posterior* box. With unit measurement
    # variance the smoothing coefficient is the cross-covariance with the
    # next prior. Propagate it through correction and prediction for each lag.
    pos, vel = p + cross, cross
    size_gain = (sqrt(size * size + 4 * size) - size) / 2
    extent = size_gain
    weights = []
    for _ in range(LOOKAHEAD):
        weights.append((pos, extent))
        vel -= cross * pos
        pos = (1 - p) * pos + vel
        extent *= 1 - size_gain
    return weights


def _center_size(box):
    left, top, right, bottom = map(float, box)
    w, h = right - left, bottom - top
    if not (w > 0 and h > 0 and isfinite(w) and isfinite(h)):
        raise ValueError("expected a finite positive-area box")
    return left + w / 2, top + h / 2, w, h


def _correct(box, track_id, later, weights):
    x, y, w, h = _center_size(box)
    # Cap each residual in units of the original box. A sudden change of
    # scale or a wrong link must have bounded influence on earlier frames.
    lx, ly = 0.12 * w, 0.12 * h
    used = 0
    for (_, residuals, _), (position, extent) in zip(later, weights):
        if track_id not in residuals:
            break
        dx, dy, dw, dh = residuals[track_id]
        x += position * max(-lx, min(lx, dx))
        y += position * max(-ly, min(ly, dy))
        w += extent * max(-lx, min(lx, dw))
        h += extent * max(-ly, min(ly, dh))
        used += 1
    if not used:
        return box, 0
    refined = x - w / 2, y - h / 2, x + w / 2, y + h / 2
    _center_size(refined)
    return refined, used


def _interior(box, width, height):
    left, top, right, bottom = box
    return left > 0 and top > 0 and right < width and bottom < height


def refine_frames(stream, *, fps, profile, frame_size):
    """Yield (payload, {id: (refined_xyxy, later_observations_used)}).

    Supply one session of (timestamp_s, observations, payload) in order.
    Each observations mapping holds only confirmed, observed IDs and maps
    them to (filtered_xyxy, associated_detection_xyxy) in the same units.
    Include empty frames. Missing IDs and cadence breaks stop refinement.
    Supply (width, height) to stop at potentially truncated observations.
    Passing None disables this guard for the research ablation only.
    Up to four subsequent updates are needed, including for empty frames.
    """
    if isinstance(fps, bool) or not isinstance(fps, Real) or not isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    if frame_size is not None:
        width, height = frame_size
        if not all(type(n) is int and n > 0 for n in frame_size):
            raise ValueError("expected positive integer frame dimensions")
    weights = _weights(profile)
    pending = deque()

    def emit():
        boxes, residuals, payload = pending.popleft()
        return payload, {
            i: _correct(box, i, pending, weights) if i in residuals else (box, 0)
            for i, box in boxes.items()
        }

    previous = None
    for timestamp, observations, payload in stream:
        if not isfinite(timestamp) or timestamp < 0 or (previous is not None and timestamp <= previous):
            raise ValueError("expected finite, nonnegative, strictly increasing timestamps")
        if previous is not None and not 0.5 <= (timestamp - previous) * fps <= 1.5:
            while pending:
                yield emit()
        previous = timestamp
        boxes, residuals = {}, {}
        for i, (filtered, measured) in observations.items():
            boxes[i] = tuple(filtered)
            state, observed = _center_size(boxes[i]), _center_size(measured)
            # A clipped observation biases center and size in the same
            # direction for multiple frames. Stop on both sides of it.
            if frame_size is not None and not (
                _interior(boxes[i], width, height) and _interior(measured, width, height)
            ):
                continue
            residuals[i] = tuple(m - p for m, p in zip(observed, state))
        pending.append((boxes, residuals, payload))
        if len(pending) > LOOKAHEAD:
            yield emit()
    while pending:
        yield emit()
