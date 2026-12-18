"""Four concurrent causal policies over the same confirmed observations."""

from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from ..run import file_hash, write_frame
from .adaptive import Adaptive
from .perspective import Perspective
from .risk import Risk
from .streams import DEV, archive, frames, load

RESULTS = Path(__file__).with_name("results")
METHODS = ("reject", "adaptive", "projection", "joint")


def model_for(name, models):
    """Exclude a development scene even when evaluating another detector on it."""
    scene = name.split("-")[:2]
    same = [s for s in DEV if s.split("-")[:2] == scene]
    fold = same[0] if same else "full"
    model = models[fold]
    expected = [s for s in DEV if s not in same]
    if model["training"] != expected:
        raise ValueError(f"Incorrect or overlapping calibration fold for {name}")
    return fold, model


class Forecast:
    def __init__(self, width, height, fps, *, scored, model):
        self.risk = Risk(width, height, fps, scored=scored, model=model)
        self.motion = Adaptive(width, height, fps, scored=scored)
        self.geometry = Perspective(width, height, fps, scored=scored)

    def update(self, rows):
        """Only the rejection control may discard a row. Keep all internal IDs."""
        original = rows[:, 2:6]
        risk = self.risk.update(rows)
        motion = self.motion.update(rows)
        geometry = self.geometry.update(rows)
        if not np.isfinite(risk).all() or not ((0 <= risk) & (risk <= 1)).all():
            raise ValueError("Invalid risk")
        # Preserve low-risk estimates. For uncertain observations, an active
        # boundary constraint takes priority over a forecast from past motion.
        projected = np.any(geometry != original, axis=1)
        adjustment = np.where(projected[:, None], geometry, motion)
        joint = np.where((risk >= 0.01)[:, None], adjustment, original)
        return risk, {"adaptive": motion, "projection": geometry, "joint": joint}


def predict(cache, group, name, models):
    width, height, fps, rows = load(cache, name)
    run = archive(group)
    ref = run["sequences"][name]
    if (name not in run["scores"]["original"] or fps != ref["fps"]
            or len(rows) != ref["counts"]["original"] or not np.all(rows[:, 6] == 1)):
        raise ValueError(f"Invalid observed rows for {name}")
    fold, model = model_for(name, models)
    forecast = Forecast(width, height, fps, scored=group != "dense", model=model)
    paths = {k: cache / k / "data" / (name + ".txt") for k in METHODS}
    risk_file = cache / (name + ".risk.npy")
    probabilities = np.empty(len(rows))
    changed = dict.fromkeys(METHODS, 0)
    offset = 0
    with ExitStack() as stack:
        handles = {}
        for k, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            handles[k] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        for frame, current in enumerate(frames(rows, ref["frames"]), 1):
            risk, estimates = forecast.update(current)
            probabilities[offset:offset + len(current)] = risk
            offset += len(current)
            ids = current[:, 1]
            original = current[:, 2:6]
            keep = risk < 0.90
            changed["reject"] += int((~keep).sum())
            write_frame(handles["reject"], frame,
                        ((*b, k) for b, k in zip(original[keep], ids[keep], strict=True)))
            for key, boxes in estimates.items():
                if boxes.shape != original.shape:
                    raise ValueError("Row count or shape changed")
                changed[key] += int(np.any(boxes != original, axis=1).sum())
                write_frame(handles[key], frame, ((*b, k) for b, k in zip(boxes, ids, strict=True)))
    if offset != len(rows):
        raise ValueError("Frame count mismatch")
    np.save(risk_file, probabilities)
    return dict(fold=fold, original_sha256=ref["output_sha256"]["original"],
                features_sha256=file_hash(cache / (name + ".npy")), risk_sha256=file_hash(risk_file),
                modified_rows=changed, trajectories={k: file_hash(p) for k, p in paths.items()})


def run(cache, group):
    models = json.loads((RESULTS / "risk_models.json").read_bytes())
    report = {}
    for name in archive(group)["sequences"]:
        print("Predicting", name, flush=True)
        report[name] = predict(cache, group, name, models)
    return report
