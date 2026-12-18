"""Causal score and crop evidence for observed people, with an explicit gap test."""

import numpy as np

from ...trials.risk import _iou
from ..repairs.forecast import Forecast
from ..repairs.policy import Reports
from .calibrate import Calibrator
from .geometry import Geometry
from .verification import Verification

PRIMARY = "combined"
METHODS = ("merged", "geometry", "visual", "calibrated", "conservative",
           "combined_observed", "without_rescue", PRIMARY)


class Comparison:
    """One instance per camera. The control tracker receives no policy feedback."""

    def __init__(self, width, height, fps, model):
        self.calibrator = Calibrator(width, height, fps, model)
        self.visual = Verification(width, height, fps)
        self.geometry = Geometry(width, height, fps)
        self.forecast = Forecast(np.array([width, height]), fps, dense=False,
                                 compensate=True, hold_size=True)
        self.frame = 0
        self.memory = max(1, round(2.5 * fps))
        self.last = {}
        self.previous = set()
        self.no_rescue = set()
        self.control_forecast = Forecast(np.array([width, height]), fps, dense=False,
                                         compensate=True, hold_size=True)

    def update(self, rows, risk, zoom, other):
        if np.any(rows[:, 0] != self.frame + 1):
            raise ValueError("Call once per frame, including empty frames")
        boxes = self.geometry.update(rows, risk, zoom, other)
        p = self.calibrator.update(rows, risk, zoom, other)
        visual = self.visual.update(rows, risk, zoom, other)
        self.frame += 1
        ids = rows[:, 1]
        self.last = {k: t for k, t in self.last.items() if self.frame - t <= self.memory}
        self.returning = np.array([k in self.last and self.last[k] < self.frame - 1
                                   for k in ids], bool)
        self.last.update(dict.fromkeys(ids, self.frame))
        self.probability = p
        # Rescue an immediately corroborated return without waiting for a streak.
        corroborated = (zoom[:, 0] > .25) & (other[:, 3] > .10)
        aligned = _iou(rows[:, 2:6], rows[:, 8:12]) >= .65
        rescue = self.returning & corroborated & aligned & (p < .25)
        # The two crop models can also support an uninterrupted weak row.
        def admit(previous):
            prior = np.array([k in previous for k in ids], bool)
            sustain = prior & corroborated & (p < .25)
            return (visual & (p < .75)) | sustain

        keep = admit(self.previous) | rescue
        control = admit(self.no_rescue)
        self.previous = set(ids[keep])
        self.no_rescue = set(ids[control])
        alternate = self.control_forecast.update(rows, p, control)
        predictions = self.forecast.update(rows, p, keep)
        empty = np.empty((0, 5))
        all_rows = np.ones(len(rows), bool)
        raw = rows[:, 2:6]
        return {
            "merged": Reports(all_rows, raw, empty),
            "geometry": Reports(all_rows, boxes, empty),
            "visual": Reports(visual, raw, empty),
            "calibrated": Reports(p < .5, raw, empty),
            "conservative": Reports(p < .95, boxes, empty),
            "without_rescue": Reports(control, boxes, alternate),
            "combined_observed": Reports(keep, boxes, empty),
            PRIMARY: Reports(keep, boxes, predictions),
        }
