"""Forecast separately from detection reports, always from actual observations."""

import numpy as np

from ...trials.risk import _iou


class Forecast:
    """Track up to five filtered observations and their shared image displacement."""

    def __init__(self, extent, fps, *, dense, compensate, hold_size=False):
        self.extent = extent
        if hold_size and (dense or not compensate):
            raise ValueError("Holding size requires compensated forecasts")
        self.hold_size = hold_size
        self.frame = 0
        self.recent = {}
        self.path = np.zeros(2)
        self.dense = dense
        self.compensate = compensate and not dense
        self.horizon = int(.2 * fps) if self.compensate else 3

    def update(self, rows, risk, keep):
        self.frame += 1
        old, self.recent = self.recent, {}
        if self.compensate:
            # Estimate common translation from actual uninterrupted measurements.
            motion = []
            for row in rows:
                k = int(row[1])
                if k in old and old[k][0] == self.frame - 1:
                    last = old[k][1][-1][0]
                    motion.append((row[2:4] + row[4:6]) / 2 - (last[:2] + last[2:]) / 2)
            if len(motion) >= 3:
                self.path = self.path + np.median(motion, axis=0)

        for row, p, emit in zip(rows, risk, keep, strict=True):
            k = int(row[1])
            t, history, _ = old.get(k, (0, (), 0.))
            if t != self.frame - 1:
                history = ()
            observation = row[2:6].copy(), self.path
            self.recent[k] = self.frame, (*history[-4:], observation), p if emit else np.inf

        # Even a withheld observation can signal a collision. A withheld
        # report cannot seed a prediction or be replaced by one here.
        result = []
        for k, (t, history, p) in old.items():
            missed = self.frame - t
            if k in self.recent or missed > self.horizon or len(history) < 2:
                continue
            first, start = history[0]
            last, end = history[-1]
            w, h = last[2:] - last[:2]
            limit = .02 if self.dense else .05
            if self.compensate and h >= 100:
                limit = .15
            if p >= limit:
                continue
            span = len(history) - 1
            pred = last + missed * ((last - first) / span)
            size = pred[2:] - pred[:2]
            margin = np.minimum(pred[:2], self.extent - pred[2:])
            if np.any(size <= 0) or np.any(margin <= .05 * size):
                continue
            conflict = _iou(pred, rows[:, 2:6]).max(initial=0.)
            if conflict >= .30 or (self.dense and missed == 1 and conflict < .10):
                continue
            if self.compensate:
                if _iou(pred, last) <= .25:
                    continue
                if self.hold_size:
                    # Keep the extrapolated center but discard noisy size velocity.
                    shift = (pred[:2] + pred[2:] - last[:2] - last[2:]) / 2
                    pred = last + np.tile(shift, 2)
                # Replace the common motion already counted in the slope.
                drift = self.path - end - (end - start) * (missed / span)
                pred += np.tile(drift, 2) + .05 * w * np.array([-1., 0., 1., 0.])
                # Final sanity check after translation and widening.
                if (np.any(pred[:2] < 0) or np.any(pred[2:] > self.extent)
                        or _iou(pred, rows[:, 2:6]).max(initial=0.) >= .50):
                    continue
            self.recent[k] = old[k]
            result.append((k, *pred))
        return np.array(result, dtype=float).reshape(-1, 5)
