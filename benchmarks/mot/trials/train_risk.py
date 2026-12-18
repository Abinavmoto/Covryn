"""Fit and validate an observation-level false positive model by held-out video."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from .risk import CUTOFFS, NAMES, matrix, predict
from .streams import DEV, load


def logistic(x, y, penalty=1., prior=None):
    """Ridge logistic regression, no resampling or prevalence adjustment.

    Features are on comparable bounded scales. The intercept is unpenalized.
    A fixed ridge prior on the calibration slope shrinks it toward one.
    """
    design = np.column_stack((np.ones(len(x)), x))
    centre = np.zeros(design.shape[1])
    if prior is not None:
        centre[1:] = prior
    w = centre.copy()
    w[0] = np.log((y.sum() + .5) / (len(y) - y.sum() + .5)) if prior is None else 0.
    ridge = np.full(len(w), float(penalty))
    ridge[0] = 0.
    for _ in range(60):
        p = expit(design @ w)
        grad = design.T @ (p - y) + ridge * (w - centre)
        if np.max(np.abs(grad)) < 1e-6:
            return w
        hessian = design.T @ ((p * (1. - p))[:, None] * design) + np.diag(ridge)
        step = np.linalg.solve(hessian, grad)
        # Bound changes in logits while probabilities are close to zero or one.
        w -= step / max(1., np.max(np.abs(design @ step)) / 4.)
    raise ValueError("Risk fit did not converge")


def export(w):
    return dict(features=list(NAMES), intercept=float(w[0]), coefficients=w[1:].tolist())


def fit_models(data):
    """Outer leave-one-video-out. Inner held-out logits calibrate each fit.

    Every video is excluded from both fitting stages for its own predictions.
    Only the final, explicitly named full model sees every development label.
    """
    valid = {n: (x[s >= 0], (s[s >= 0] == 0).astype(float)) for n, (x, s) in data.items()}

    @lru_cache(maxsize=None)
    def fit(names):
        return logistic(np.vstack([valid[n][0] for n in names]),
                        np.concatenate([valid[n][1] for n in names]))

    models = {}
    for held in (*data, 'full'):
        train = tuple(n for n in data if n != held)
        logits = []
        target = []
        for test in train:
            w = fit(tuple(n for n in train if n != test))
            x, y = valid[test]
            logits.append(w[0] + x @ w[1:])
            target.append(y)
        intercept, slope = logistic(np.concatenate(logits)[:, None], np.concatenate(target),
                                    penalty=5., prior=1.)
        if slope <= 0.:
            raise ValueError("Held-video predictions have no transferable positive slope")
        raw = fit(train)
        calibrated = raw * slope
        calibrated[0] += intercept
        models[held] = dict(export(calibrated), calibration=[float(intercept), float(slope)],
                            training=list(train))
    return models


def diagnostics(status, probability):
    """Evaluate baseline assignments. Suppression needs separate tracker rescoring."""
    mask = status >= 0
    y = (status[mask] == 0).astype(float)
    p = np.clip(probability[mask], 1e-15, 1 - 1e-15)
    edges = (0., .01, .05, .10, .25, .50, .75, .90, 1.)
    bins = []
    for lo, hi in zip(edges, edges[1:]):
        inside = (p >= lo) & (p < hi)
        if inside.any():
            bins.append(dict(interval=[lo, hi], n=int(inside.sum()),
                             predicted=float(p[inside].mean()), observed=float(y[inside].mean())))
    counts = {}
    for cutoff in CUTOFFS:
        withheld = status[probability >= cutoff]
        counts[str(cutoff)] = dict(fp=int(sum(withheld == 0)), tp=int(sum(withheld == 1)),
                                   ignored=int(sum(withheld < 0)))
    return dict(n=len(y), false_positives=int(y.sum()), mean_risk=float(p.mean()),
                brier=float(np.mean((p-y)**2)),
                log_loss=-float(np.mean(y*np.log(p)+(1.-y)*np.log1p(-p))),
                reliability=bins, withheld=counts)


def validate(data, models):
    reports = {}
    groups = {}
    for name, (x, status) in data.items():
        model = models[name]
        if name in model["training"]:
            raise ValueError("Video leaked into its evaluation fit")
        p = predict(x, model)
        reports[name] = diagnostics(status, p)
        groups.setdefault(name.split('-')[0], []).append((status, p))
    for group, seq in groups.items():
        reports[group] = diagnostics(*(np.concatenate(parts) for parts in zip(*seq)))
    return reports


def development(cache):
    data = {}
    for name in DEV:
        width, height, fps, rows = load(cache, name)
        x = matrix(rows, width, height, fps, scored=name.startswith('MOT17'))
        status = np.load(cache / (name + '.status.npy'))
        if status.shape != (len(x),) or not np.isin(status, (-1, 0, 1)).all():
            raise ValueError(f"Invalid training status for {name}")
        data[name] = (x, status)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data = development(args.cache)
    models = fit_models(data)
    for filename, report in [('risk_models.json', models), ('risk_cv.json', validate(data, models))]:
        (args.output / filename).write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
