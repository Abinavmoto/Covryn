"""Rebuild confidence.py weights from the 12 previously scored DanceTrack videos."""

import argparse
from configparser import ConfigParser
from io import StringIO
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from benchmarks.mot.run import write_frame
from benchmarks.mot.trials.paired import trace
from benchmarks.mot.trials.streams import frames
from .confidence import BIAS, WEIGHTS, Confidence

# Do not discover training files by wildcard. The cache may also contain new videos.
DEVELOPMENT = ("0004", "0005", "0007", "0010", "0014", "0041",
               "0047", "0063", "0077", "0079", "0081", "0090")


def observations(cache, root, target, number):
    name = "dancetrack" + number
    config = ConfigParser()
    config.read(root / name / "seqinfo.ini", encoding="utf-8")
    with np.load(cache / (name + ".npz"), allow_pickle=False) as archive:
        rows = archive["rows"]
    model = Confidence()
    reports, values = StringIO(), []
    for t, block in enumerate(frames(rows, config.getint("Sequence", "seqLength")), 1):
        values.append(model.features(block))
        write_frame(reports, t, ((*r[2:6], r[1]) for r in block))
    path = target / "merged" / "data" / (name + ".txt")
    if reports.getvalue().encode("ascii") != path.read_bytes():
        raise ValueError(f"Source reports or ordering differ on {name}")
    run = trace(root, target, name, "merged", "MOT17")
    if len(run.status) != len(rows) or np.any(run.status < 0):
        raise ValueError(f"Missing or ignored labels on {name}")
    return np.vstack(values), 1. - run.status.astype(float)


def fit(x, y):
    """Fit logistic regression with L2 penalty 100 on standardized slopes."""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-7] = 1.
    z = (x - mean) / scale

    def objective(weights):
        linear = z @ weights[1:] + weights[0]
        cost = np.logaddexp(0., linear).sum() - linear @ y + 50. * (weights[1:] @ weights[1:])
        grad = expit(linear) - y
        return cost, np.r_[grad.sum(), grad @ z + 100. * weights[1:]]

    result = minimize(objective, np.zeros(z.shape[1] + 1), method="L-BFGS-B",
                      jac=True, options={"maxiter": 70})
    if not result.success:
        raise ValueError(result.message)
    slopes = result.x[1:] / scale
    return result.x[0] - slopes @ mean, slopes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="DanceTrack val folder")
    parser.add_argument("--cache", required=True, type=Path, help="Twelve development NPZ files")
    parser.add_argument("--target", required=True, type=Path, help="Folder above merged/data")
    args = parser.parse_args()
    clips = [observations(args.cache, args.root, args.target, n) for n in DEVELOPMENT]
    x = np.asfortranarray(np.vstack([v for v, _ in clips]))
    y = np.concatenate([v for _, v in clips])
    if x.shape != (85430, 13) or y.sum() != 8238:
        raise ValueError("Unexpected source reports")
    bias, slopes = fit(x, y)
    print("Intercept", bias)
    print("Coefficients", slopes.tolist())
    np.testing.assert_allclose(np.r_[bias, slopes], np.r_[BIAS, WEIGHTS], rtol=1e-6, atol=1e-7)
