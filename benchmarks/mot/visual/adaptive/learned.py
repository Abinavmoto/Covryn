"""Causal, bounded corrections to observed pedestrian boxes.

Only the training command reads development labels. No corrected box
enters tracking, estimation of subsequent features, or another stream.
"""

import argparse
import json
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("weights.json")
GROUPS = ("dev", "dance", "kitti", "person")
AXIS = ("measured_offset", "crop_offset", "recent_measured", "recent_crop", "edge_direction")
SHAPE = ("intercept", "log_aspect", "relative_aspect", "log_height", "measured_w",
         "measured_h", "crop_w", "crop_h", "recent_crop_w", "recent_crop_h",
         "horizontal_edge", "vertical_edge", "motion_x", "motion_y", "confidence")
LIMITS = np.array([.05, .05, .12, .08])


def load_model(group):
    """Use a leave-dataset-out fit for development and full elsewhere."""
    if group not in (*GROUPS, "full"):
        raise ValueError("Unknown box correction fold")
    model = json.loads(WEIGHTS.read_bytes())["models"][group]
    if set(model["training"]) != set(GROUPS) - {group}:
        raise ValueError("Incorrect training split")
    return model


def residual(box, target):
    span = box[:, 2:] - box[:, :2]
    size = target[:, 2:] - target[:, :2]
    delta = (target[:, :2] + target[:, 2:] - box[:, :2] - box[:, 2:]) / 2.
    return np.column_stack((delta / span, np.log(size / span)))


class _Design:
    def __init__(self, width, height, fps):
        if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
            raise ValueError("Invalid frame dimensions or rate")
        self.extent = np.array([width, height])
        self.recent = {}

    def update(self, rows, zoom):
        if not len(rows):
            self.recent = {}
            return np.empty((0, 2, len(AXIS))), np.empty((0, len(SHAPE)))
        ids = rows[:, 1]
        box, raw = rows[:, 2:6], rows[:, 8:12]
        span = box[:, 2:] - box[:, :2]
        if (not np.isfinite(rows).all() or np.any(span <= 0)
                or np.any(raw[:, 2:] <= raw[:, :2]) or len(set(ids)) != len(ids)):
            raise ValueError("Expected finite, valid observations with unique IDs")
        size = zoom[:, 3:] - zoom[:, 1:3]
        use = (zoom[:, 0] >= .1) & np.isfinite(zoom).all(axis=1) & (size > 0).all(axis=1)
        proposal = np.where(use[:, None], zoom[:, 1:], box)
        measured = residual(box, raw).clip(-.4, .4)
        crop = residual(box, proposal).clip(-.4, .4)
        current = np.column_stack((measured[:, :2], crop))
        prior = np.array([self.recent.get(k, x) for k, x in zip(ids, current, strict=True)])
        self.recent = dict(zip(ids, .5 * (prior + current), strict=True))
        left = raw[:, :2] <= .05 * span
        right = self.extent - raw[:, 2:] <= .05 * span
        axis = np.stack((measured[:, :2], crop[:, :2], prior[:, :2],
                         prior[:, 2:4], right.astype(float) - left), axis=2)
        aspect = span[:, 0] / span[:, 1]
        typical = np.median(aspect) if len(ids) >= 3 else .4
        shape = np.column_stack((np.ones(len(ids)), np.log(aspect / .4),
                                 np.log(aspect / typical), np.log(span[:, 1] / 100.),
                                 measured[:, 2:], crop[:, 2:], prior[:, 4:],
                                 left | right, abs(measured[:, :2]), rows[:, 7] - .5))
        return axis, shape.clip(-1.5, 1.5)


class Learned:
    """Apply a fixed model once per frame, including empty frames."""

    def __init__(self, width, height, fps, model):
        self.state = _Design(width, height, fps)
        self.axis = np.asarray(model["axis"], float)
        self.shape = np.asarray(model["shape"], float)
        if (self.axis.shape != (2, len(AXIS)) or self.shape.shape != (len(SHAPE), 2)
                or not np.isfinite(self.axis).all() or not np.isfinite(self.shape).all()):
            raise ValueError("Unexpected box model")

    def update(self, rows, risk, zoom, other):
        if rows.shape != (len(rows), 13) or zoom.shape != (len(rows), 5):
            raise ValueError("Expected aligned rows and crop proposals")
        axis, shape = self.state.update(rows, zoom)
        movement = (axis * self.axis).sum(axis=2)
        delta = np.column_stack((movement, shape @ self.shape))
        return adjust(rows[:, 2:6], delta)


def adjust(box, delta):
    # Centres move at most 5% per axis. Enlarge cautiously, accounting
    # for uncertainty at occlusions where the detector can miss extremities.
    shift = np.clip(delta[:, :2], -LIMITS[:2], LIMITS[:2])
    growth = np.clip(np.expm1(delta[:, 2:]), 0., LIMITS[2:])
    span = box[:, 2:] - box[:, :2]
    return box + np.column_stack(((shift - growth / 2) * span, (shift + growth / 2) * span))


def _fit(x, y):
    """Huber regression with ridge stabilization on bounded features."""
    weight = np.ones(len(x))
    for _ in range(5):
        w = x.T * weight
        beta = np.linalg.solve(w @ x + 10. * np.eye(x.shape[1]), w @ y)
        weight = .12 / np.maximum(.12, abs(x @ beta - y))
    return beta


def fit(data, groups):
    axis, shape, target = [np.concatenate(parts) for parts in zip(*(data[g] for g in groups),
                                                                strict=True)]
    # No intercept in either offset model. Mirroring the evidence must
    # reverse the corresponding movement and leave predicted size unchanged.
    offsets = np.stack([_fit(axis[:, k], target[:, k]) for k in (0, 1)])
    sizes = np.column_stack([_fit(shape, target[:, k]) for k in (2, 3)])
    return dict(training=list(groups), pairs=len(axis), axis=offsets.tolist(), shape=sizes.tolist())


def pair(box, gt):
    """Match unadjusted observations to development annotations one-to-one."""
    from scipy.optimize import linear_sum_assignment

    common = np.minimum(box[:, None, 2:], gt[:, 2:]) - np.maximum(box[:, None, :2], gt[:, :2])
    intersection = np.maximum(common, 0.).prod(axis=2)
    area = (box[:, 2:] - box[:, :2]).prod(axis=1)
    truth = (gt[:, 2:] - gt[:, :2]).prod(axis=1)
    overlap = intersection / (area[:, None] + truth - intersection)
    i, j = linear_sum_assignment(-np.where(overlap >= .3, overlap, 0.))
    valid = overlap[i, j] >= .3
    return i[valid], j[valid]


def training_group(group, root, cache):
    """Read only frozen PR20 development data. No holdout path is accepted."""
    from ...trials.streams import frames
    from ..holdout.inputs import digest
    from ..returning.replay import specs
    from ..returning.score import dataset, verify

    spec = specs(group)
    folder = cache / group
    record = verify(group, folder, root)
    ds, _ = dataset(group, root, folder, list(spec), ["merged"])
    samples = []
    for name, info in spec.items():
        with np.load(folder / (name + ".npz")) as stream:
            arrays = dict(stream)
        if digest(arrays) != record["sequences"][name]["arrays_sha256"]:
            raise ValueError("Changed development features")
        raw = ds.get_raw_seq_data("merged", name)
        labels = ds.get_preprocessed_seq_data(raw, "pedestrian")["gt_dets"]
        state = _Design(info["width"], info["height"], info["fps"])
        offset = 0
        for rows, boxes in zip(frames(arrays["rows"], info["frames"]), labels, strict=True):
            gt = boxes.reshape(-1, 4).copy()
            if group != "kitti":
                # MOT uses one-based xywh. KITTI uses zero-based xyxy.
                gt[:, 2:] += gt[:, :2]
                gt -= 1
            axis, shape = state.update(rows, arrays["zoom"][offset:offset + len(rows)])
            offset += len(rows)
            i, j = pair(rows[:, 2:6], gt)
            if len(i):
                samples.append((axis[i], shape[i], residual(rows[i, 2:6], gt[j])))
    return tuple(np.concatenate(v) for v in zip(*samples, strict=True))


def main():
    from ..returning.extract import CACHE

    parser = argparse.ArgumentParser(description=__doc__)
    for group in GROUPS:
        parser.add_argument("--" + group, type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    data = {k: training_group(k, getattr(args, k), args.cache) for k in GROUPS}
    models = {k: fit(data, [g for g in GROUPS if g != k]) for k in (*GROUPS, "full")}
    result = dict(axis_features=list(AXIS), size_features=list(SHAPE), models=models)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
