"""A causal reporting check for thin pedestrian detections, trained on 12 prior clips."""

import numpy as np


# Logistic coefficients in features() order, with regularization on standardized inputs.
# A new model instance belongs to one clip. No detector or tracker feedback.
BIAS = -0.12850664808580792
WEIGHTS = np.array([
    -1.6889174042983979, 5.550718264367592, 2.2251943072471385,
    -1.5571283642050757, 2.069059216085155, 2.3477001669227304,
    -0.96565118519988, -0.5490003345128653, -2.0791433697934734,
    2.103274433624455, 8.875552017416014, 17.008528163010187,
    16.752124043549166,
])


class Confidence:
    def __init__(self, aggressive=False):
        self.recent = {}
        self.aggressive = aggressive

    def features(self, rows):
        if not len(rows):
            self.recent = {}
            return np.empty((0, len(WEIGHTS)))
        low, high = rows[:, 2:4], rows[:, 4:6]
        center = (high + low) * .5
        w, h = (high - low).T
        aspect = w / h
        height = h / np.median(h)
        score = rows[:, 7]
        # How much of this report is also covered by stronger or weaker peers?
        inter = np.maximum(0, np.minimum(high[:, None], high) - np.maximum(low[:, None], low))
        cover = inter.prod(axis=2) / (w * h)[:, None]
        np.fill_diagonal(cover, 0.)
        total = np.minimum(1., cover.sum(axis=1))
        strongest = np.max(cover * score, axis=1)
        shift = np.abs(center[:, 0] - .5 * (rows[:, 8] + rows[:, 10])) / w
        discrepancy = np.abs(np.log((rows[:, 11] - rows[:, 9]) / h))

        # The current observation counts. Any missing ID loses its history.
        frame = np.column_stack((score, aspect, height, total, discrepancy, center, h))
        self.recent = {key: (*self.recent.get(key, ())[-7:], obs)
                       for key, obs in zip(rows[:, 1], frame, strict=True)}
        windows = list(self.recent.values())
        # Pad short histories with their first observation for training and the
        # aggressive diagnostic. The default decision needs all eight reports.
        length = np.array([len(v) for v in windows])
        seq = np.array([(v[0],) * (8 - len(v)) + v for v in windows])
        mean = seq.mean(axis=1)
        change = np.ptp(seq[:, :, 5:7], axis=1) / mean[:, 7:8]
        drift = np.hypot(*change.T)
        return np.column_stack((
            score * score, np.maximum(0., .35 - aspect), np.abs(np.log(height)),
            strongest, total, shift, length / 8., np.minimum(1., rows[:, 12] / 30.),
            seq[:, :, 0].max(axis=1), seq[:, :, 0].std(axis=1), mean[:, 4],
            np.maximum(0., .10 - drift) * np.abs(np.log(mean[:, 2])),
            np.maximum(0., .35 - mean[:, 1]) * mean[:, 3],
        ))

    def update(self, rows, det):
        """Return a keep mask without changing inputs. Only linked measurements matter."""
        x = self.features(rows)
        risk = x @ WEIGHTS + BIAS
        # Compare log odds directly. The two risk cutoffs are 0.80 and 0.75.
        thin = x[:, 1] > .01
        if self.aggressive:
            return ~(thin & (risk >= np.log(3.)))
        return ~(thin & (x[:, 6] == 1.) & (risk >= np.log(4.)))
