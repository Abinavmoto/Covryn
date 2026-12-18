"""Held-scene calibration of CLEAR false positive risk on selected observations.

Diagnostic only. No box is added, removed, changed or reassigned.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from ..dense import check_inputs
from ..run import file_hash
from ..trials.budget import Shortlist
from ..trials.forecast import RESULTS, model_for
from ..trials.paired import trace
from ..trials.streams import DEFAULT, archive, frames, source
from ..trials.train_risk import logistic
from ..video import SPLITS
from .extract import OUTPUT, inputs

TRAIN = SPLITS["development"]
TEST = SPLITS["diagnostic"]
PIXELS = ["zoom", "proposal_iou", "continuity", "ink", "hog", "nanodet"]


def shortlist(rows, risk, length):
    """Recreate the online budget, before observing any assignment labels."""
    if risk.shape != (len(rows),) or not ((risk >= 0) & (risk <= 1)).all():
        raise ValueError("Invalid original risk")
    selected = np.zeros(len(rows), dtype=bool)
    selector, start = Shortlist(5), 0
    for current in frames(rows, length):
        end = start + len(current)
        selected[start + selector.update(risk[start:end])] = True
        start = end
    if selected.sum() != len(rows) // 5:
        raise ValueError("Selection differs from query budget")
    return selected


def features(risk, filtered, zoom, other):
    """No proposal is missing evidence, distinct from zero detector confidence."""
    proposed = zoom[:, 1:5]
    absent = np.isnan(proposed).all(axis=1)
    if np.any(~absent & ~np.isfinite(proposed).all(axis=1)):
        raise ValueError("Partial proposal")
    size = proposed[:, 2:] - proposed[:, :2]
    if np.any(size[~absent] <= 0):
        raise ValueError("Invalid proposal")
    common = np.minimum(filtered[:, 2:], proposed[:, 2:]) - np.maximum(filtered[:, :2], proposed[:, :2])
    intersection = np.maximum(common, 0).prod(axis=1)
    area = (filtered[:, 2:] - filtered[:, :2]).prod(axis=1)
    iou = intersection / (area + size.prod(axis=1) - intersection)
    p = np.clip(risk, 1e-6, 1 - 1e-6)
    return np.column_stack((np.log(p) - np.log1p(-p), zoom[:, 0], iou, other))


def _design(x, fill):
    # Only visual columns can abstain. Include flags even if a visual channel
    # never abstained on the training set.
    return np.column_stack((np.where(np.isnan(x), fill, x), np.isnan(x[:, 1:])))


def fit(x, y):
    """One unweighted fit, sum of log losses plus half the squared slopes."""
    if not np.isfinite(x[:, 0]).all() or np.isinf(x).any() or not 0 < y.sum() < len(y):
        raise ValueError("Need valid features and both classes")
    fill = np.nansum(x, axis=0) / np.maximum(1, np.isfinite(x).sum(axis=0))
    design = _design(x, fill)
    mean, std = design.mean(axis=0), design.std(axis=0)
    std[std < 1e-12] = 1.
    params = logistic((design - mean) / std, y, penalty=1.)
    names = PIXELS[:x.shape[1] - 1]
    return dict(features=["risk_logit", *names, *[f"{n}_missing" for n in names]],
                fill=fill.tolist(), mean=mean.tolist(), std=std.tolist(),
                intercept=float(params[0]), slopes=params[1:].tolist())


def predict(model, x):
    z = (_design(x, model["fill"]) - model["mean"]) / model["std"]
    return expit(model["intercept"] + z @ model["slopes"])


def metrics(y, p):
    """Non-interpolated average precision at distinct thresholds. FP is positive."""
    if not len(y) or p.shape != y.shape or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Need a nonempty evaluated sample with valid probabilities")
    order = np.argsort(-p, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(p[order])) + 1, len(p)]
    hits = np.cumsum(y[order])[ends - 1]
    ap = float((np.diff(np.r_[0, hits]) @ (hits / ends)) / hits[-1]) if hits[-1] else None
    q = np.clip(p, 1e-15, 1 - 1e-15)
    return dict(n=len(y), fp=int(y.sum()), prevalence=float(y.mean()),
                mean_risk=float(p.mean()), ap=ap, brier=float(np.mean((p - y) ** 2)),
                log_loss=-float(np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))))


def sample(name, cache, visual, root, run, risk_run, models):
    fold, _ = model_for(name, models)
    ref = risk_run["sequences"][name]
    if fold != ref["fold"] or (name in TEST) != (fold == "full"):
        raise ValueError(f"Unexpected risk training fold for {name}")
    _, _, fps, length, rows, risk = inputs(cache, name)
    selected = shortlist(rows, risk, length)
    record = dict(fold=fold, risk_sha256=ref["risk_sha256"], selected=int(selected.sum()))
    arrays = {}
    for part, columns in (("zoom", 5), ("other", 4)):
        path = visual / f"{name}.{part}.npy"
        meta = json.loads(path.with_suffix(".json").read_bytes())
        expected = dict(name=name, frames=length, fps=fps, rows=len(rows),
                        queries=record["selected"], features_sha256=file_hash(path))
        if any(meta[k] != v for k, v in expected.items()):
            raise ValueError(f"Changed {part} features or metadata for {name}")
        if record.setdefault("jpeg_sha256", meta["jpeg_sha256"]) != meta["jpeg_sha256"]:
            raise ValueError(f"Different source images for {name}")
        record[part + "_sha256"] = meta["features_sha256"]
        a = np.load(path)
        if a.shape != (len(rows), columns) or np.isinf(a).any() or not np.isnan(a[~selected]).all():
            raise ValueError(f"Invalid {part} data or queries outside budget")
        arrays[part] = a[selected]
    x = features(risk[selected], rows[selected, 2:6], arrays["zoom"], arrays["other"])
    old = trace(root, cache, name, "original", "MOT17")
    if len(old.status) != len(rows) or any(run["scores"]["original"][name][k] != v
                                           for k, v in old.counts.items()):
        raise ValueError(f"Original CLEAR assignments changed for {name}")
    status = old.status[selected]
    valid = status >= 0
    y = (status[valid] == 0).astype(float)
    record.update(ignored=int((~valid).sum()), evaluated=len(y), fp=int(y.sum()),
                  missing=dict(zip(PIXELS, np.isnan(x[valid, 1:]).sum(axis=0).tolist(), strict=True)))
    return x[valid], y, record


def experiment(data, cache, visual):
    run = archive("frcnn")
    root = source(data, "frcnn")
    check_inputs(root, run["sequences"], sorted(TRAIN + TEST))
    risk_run = json.loads((RESULTS / "frcnn.json").read_bytes())
    path = RESULTS / "risk_models.json"
    if file_hash(path) != risk_run["source_sha256"]["results/risk_models.json"]:
        raise ValueError("Changed first-stage risk models")
    models = json.loads(path.read_bytes())
    records = {}

    def read(name):
        x, y, records[name] = sample(name, cache, visual, root, run, risk_run, models)
        return x, y

    # Fit both models before opening any held-scene features or assignments.
    train = [read(name) for name in TRAIN]
    x, y = (np.concatenate(items) for items in zip(*train, strict=True))
    fitted = dict(risk=fit(x[:, :1], y), risk_visual=fit(x, y))
    held = {name: read(name) for name in TEST}
    held["COMBINED_SEQ"] = tuple(np.concatenate(items) for items in zip(*held.values(), strict=True))
    scores = {key: {name: metrics(target, predict(model, values[:, :len(model["fill"])]))
                    for name, (values, target) in held.items()} for key, model in fitted.items()}
    return dict(group="MOT17 train FRCNN", train=TRAIN, held_out=TEST,
                selected_interval=5, target="Original CLEAR FP, excluding distractors",
                sequences=records, models=fitted, scores=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT / "calibration.json")
    args = parser.parse_args()
    report = experiment(args.data, args.cache, args.visual)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", args.output)


if __name__ == "__main__":
    main()
