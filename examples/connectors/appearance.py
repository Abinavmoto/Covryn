"""Optional, fixed-size colour samples from unannotated BGR detector input."""

import numpy as np


def sample_colors(image, rows):
    """Return a median RGB triplet or None for each detector row, in input order.

    A box must support a distinct 9 × 9 interior grid. Exclude pixels shared
    with another strong detection, even across classes. Overlapping boxes
    cannot indicate which object is in front.
    """
    if (image.ndim != 3 or image.shape[2] != 3
            or image.dtype != np.uint8 or not image.size):
        raise ValueError("Expected a nonempty uint8 BGR frame with three channels")
    if not rows:
        return []
    height, width = image.shape[:2]
    boxes = np.asarray([row["bbox"] for row in rows], dtype=np.float64)
    if boxes.shape != (len(rows), 4) or not np.isfinite(boxes).all():
        raise ValueError("Expected finite xyxy boxes")
    left, top, right, bottom = np.clip(boxes, 0, [width, height, width, height]).T
    strong = np.array([row["confidence"] >= 0.35 for row in rows])
    colors = [None] * len(rows)
    keep = np.flatnonzero((right - left >= 10) & (bottom - top >= 10))
    if not keep.size:
        return colors

    # Batch all 81-pixel grids. Only boxes with a possible occluder need
    # individual masking. The clipped interior offsets stay in bounds.
    steps = np.arange(1, 10)
    x = np.floor(left[keep, None] + (right - left)[keep, None] * steps / 10).astype(int)
    y = np.floor(top[keep, None] + (bottom - top)[keep, None] * steps / 10).astype(int)
    other = (strong & (left <= x[:, -1, None]) & (right > x[:, 0, None])
             & (top <= y[:, -1, None]) & (bottom > y[:, 0, None]))
    indices = np.arange(keep.size)
    other[indices, keep] = False
    pixels = image[y[:, :, None], x[:, None, :]]
    visible = np.full(keep.size, 81)
    for i in np.flatnonzero(other.any(axis=1)):
        mask = other[i]
        inside_x = (x[i] >= left[mask, None]) & (x[i] < right[mask, None])
        inside_y = (y[i] >= top[mask, None]) & (y[i] < bottom[mask, None])
        covered = (inside_y[:, :, None] & inside_x[:, None, :]).any(axis=0)
        visible[i] -= covered.sum()
        pixels[i, covered] = 255  # Sort covered values past all smaller visible samples.

    # Median of the visible prefix. Widen before averaging two byte values.
    channels = pixels.reshape(-1, 81, 3)
    channels.sort(axis=1)
    lower = channels[indices, (visible - 1) // 2].astype(int)
    upper = channels[indices, visible // 2]
    rgb = ((lower + upper) // 2)[:, ::-1]
    for index, color, count in zip(keep, rgb.tolist(), visible):
        if count >= 9:
            colors[index] = color
    return colors
