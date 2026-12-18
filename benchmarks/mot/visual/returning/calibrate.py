"""Estimate CLEAR false-positive risk on observed YOLOX-Nano reports.

One logistic fit per excluded video for development. Only the full fit is
for subsequent cameras. The coefficients do not transfer to other detectors.
Forecasts and ignored observations are never training targets.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from ...trials.risk import Features, NAMES, _iou
from ..calibrate import metrics

MODEL = Path(__file__).with_name("calibration.json")
FEATURES = (
    "prior_log_odds", "confidence", "recent_strength", "first", "gap", "run_length",
    "previous_disagreement", "innovation", "relative_height", "shape_deviation",
    "edge", "neighbour_overlap", "log_height", "age", "returning",
    "zoom", "zoom_agreement", "nanodet", "hog", "previous_support",
)
NO_CROPS = FEATURES[:FEATURES.index("zoom")]
PENALTY = 5.


class Design:
    """Use contemporaneous features and bounded same-ID history only."""

    def __init__(self, width, height, fps):
        self.state = Features(width, height, fps, scored=True)
        self.previous = {}
        self.fps = fps

    def update(self, rows, risk, zoom, other):
        n = len(rows)
        if (rows.shape != (n, 13) or risk.shape != (n,) or zoom.shape != (n, 5)
                or other.shape != (n, 4) or not np.all((risk >= 0.) & (risk <= 1.))
                or not np.isfinite(rows).all() or np.isinf(zoom).any() or np.isinf(other).any()
                or np.any(rows[:, 6] != 1) or np.any(rows[:, 12] < 1)):
            raise ValueError("Expected aligned observed rows, probabilities and verifier features")
        ids, boxes = rows[:, 1], rows[:, 2:6]
        x = self.state.update(self.state.frame + 1, ids, boxes, rows[:, 8:12], rows[:, 7])
        fields = dict(zip(NAMES, x.T, strict=True))
        # Missing crop responses contribute no positive support. The same
        # detector runs on full images and crops, so avoid independence claims.
        z, nano, hog = np.nan_to_num(np.array([zoom[:, 0], other[:, 3], other[:, 2]]))
        agreement = np.nan_to_num(_iou(boxes, zoom[:, 1:]))
        support = (z * agreement + nano) / 2
        prior = np.array([self.previous.get(k, s) for k, s in zip(ids, support, strict=True)])
        self.previous = dict(zip(ids, .5 * (prior + support), strict=True))
        p = np.clip(risk, 1e-4, 1. - 1e-4)
        fields.update(
            prior_log_odds=np.log(p / (1 - p)), confidence=rows[:, 7],
            log_height=np.log2((boxes[:, 3] - boxes[:, 1]) / 100.),
            age=np.log2(1. + rows[:, 12] / self.fps),
            returning=fields["gap"] > 0., zoom=z, zoom_agreement=agreement,
            nanodet=nano, hog=hog, previous_support=prior,
        )
        return np.column_stack([fields[k] for k in FEATURES])


def predict(model, x):
    return expit(model["intercept"] + x @ np.asarray(model["coefficients"]))


class Calibrator:
    """One instance per stream. Call once per frame including empty frames."""

    def __init__(self, width, height, fps, model):
        if (tuple(model["features"]) != FEATURES or len(model["coefficients"]) != len(FEATURES)
                or not np.isfinite([model["intercept"], *model["coefficients"]]).all()):
            raise ValueError("Invalid YOLOX calibration coefficients")
        self.model = model
        self.design = Design(width, height, fps)

    def update(self, rows, risk, zoom, other):
        return predict(self.model, self.design.update(rows, risk, zoom, other))


def fit(data, names, *, crops=True):
    from ...trials.train_risk import logistic

    features = FEATURES if crops else NO_CROPS
    x = np.vstack([data[k][0][:, :len(features)] for k in names])
    y = np.concatenate([data[k][1] for k in names])
    if not 0 < y.sum() < len(y):
        raise ValueError("Training needs both hits and false positives")
    w = logistic(x, y, penalty=PENALTY)
    return dict(training=list(names), features=list(features), intercept=float(w[0]),
                coefficients=w[1:].tolist())


def report(y, p):
    result = metrics(y, p)
    # These thresholds audit a ranking on frozen assignments. Removing reports
    # can change CLEAR matches and requires a separate end-to-end evaluation.
    positives = y == 1
    for threshold in (.5, .9):
        suspect = p >= threshold
        result[f"fp_recall_at_{threshold}"] = (
            float(suspect[positives].mean()) if positives.any() else None)
        result[f"tp_retained_at_{threshold}"] = (
            float((~suspect[~positives]).mean()) if (~positives).any() else None)
    return result


def train(data):
    # Measure what the extra crops buy on identical held-video folds.
    models, scores, folds = {}, {}, []
    for name, (x, y, risk) in data.items():
        training = [k for k in data if k != name]
        models[name] = fit(data, training)
        no_crops = predict(fit(data, training, crops=False), x[:, :len(NO_CROPS)])
        p = predict(models[name], x)
        scores[name] = dict(original=report(y, risk), calibrated=report(y, p))
        folds.append((y, risk, p, no_crops, 1. - x[:, FEATURES.index("confidence")]))
    y, risk, p, no_crops, inverse = [np.concatenate(a) for a in zip(*folds, strict=True)]
    scores["pooled"] = dict(original=report(y, risk), calibrated=report(y, p))
    models["full"] = fit(data, list(data))
    baselines = dict(one_minus_confidence=report(y, inverse), without_crops=report(y, no_crops))
    return dict(detector="YOLOX-Nano", penalty=PENALTY, models=models, scores=scores,
                pooled_baselines=baselines)


def sample(name, root, dev, reference):
    """Check the label assignment against PR19's exact merged report order."""
    from ...trials.paired import trace
    from ...trials.streams import frames
    from ..holdout.inputs import SCENES, check, digest

    spec = SCENES[name]
    previous = MODEL.parent.parent / "holdout/results/sensitivity.json"
    expected = json.loads(previous.read_bytes())["sequences"][name]
    merged = reference / "merged/data" / (name + ".txt")
    check(merged, expected["output_sha256"]["merged"])
    check(root / name / "gt/gt.txt", spec["labels_sha256"])
    check(root / name / "seqinfo.ini", spec["metadata_sha256"])
    with np.load(dev / (name + ".npz")) as stream:
        arrays = dict(stream)
    rows, risk, zoom, other = (arrays[k] for k in ("rows", "risk", "zoom", "other"))
    original = np.loadtxt(merged, delimiter=",", ndmin=2)
    np.testing.assert_array_equal(rows[:, :2], original[:, :2])
    np.testing.assert_allclose(rows[:, 2:4] + 1, original[:, 2:4], rtol=0., atol=5.1e-7)
    np.testing.assert_allclose(rows[:, 4:6] - rows[:, 2:4], original[:, 4:6], rtol=0., atol=5.1e-7)
    design = Design(spec["width"], spec["height"], spec["fps"])
    x, offset = [], 0
    for frame in frames(rows, spec["frames"]):
        sl = slice(offset, offset + len(frame))
        x.append(design.update(frame, risk[sl], zoom[sl], other[sl]))
        offset = sl.stop
    labels = trace(root, reference, name, "merged", "MOT15").status
    valid = labels >= 0
    return (np.vstack(x)[valid], (labels[valid] == 0).astype(float), risk[valid]), digest(arrays)


def main():
    from ..holdout.inputs import CACHE, ROOT, SCENES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dev", type=Path, default=Path("benchmark-output/returning/dev"))
    parser.add_argument("--reference", type=Path, default=CACHE / "sensitivity")
    parser.add_argument("--out", type=Path, default=MODEL)
    args = parser.parse_args()
    data, hashes = {}, {}
    for name in SCENES:
        data[name], hashes[name] = sample(name, args.root, args.dev, args.reference)
    result = train(data)
    result["arrays_sha256"] = hashes
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(json.dumps(result["scores"]["pooled"], indent=2))


if __name__ == "__main__":
    main()
