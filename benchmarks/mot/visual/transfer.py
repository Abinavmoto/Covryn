"""Apply a training-only veto cutoff and rescore three held-out scenes."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..evaluate import evaluate
from ..run import file_hash, write_frame
from ..trials.forecast import RESULTS as TRIALS
from ..trials.paired import changes, trace
from ..trials.streams import DEFAULT, archive, frames, source
from .calibrate import TRAIN, TEST, features, predict, sample, shortlist
from .compare import RESULTS, decision, read_features
from .extract import OUTPUT, inputs


def cutoff(model, x, y):
    """Withhold only above the largest probability assigned to any training hit."""
    p = predict(model, x[:, :len(model["fill"])])
    limit = float(np.max(p[y == 0]))
    return dict(limit=limit, above=int((p > limit).sum()))


def replay(name, cache, visual, models, rules):
    _, _, fps, length, rows, risk = inputs(cache, name)
    zoom, other, _ = read_features(visual, name, length, fps, len(rows))
    selected = shortlist(rows, risk, length)
    x = features(risk[selected], rows[selected, 2:6], zoom[selected], other[selected])
    result = {}
    for key, model in models.items():
        path = visual / key / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        drop = np.zeros(len(rows), dtype=bool)
        drop[selected] = predict(model, x[:, :len(model["fill"])]) > rules[key]["limit"]
        with path.open("w", encoding="ascii", newline="\n") as out:
            for t, current in enumerate(frames(rows[~drop], length), 1):
                write_frame(out, t, ((*r[2:6], r[1]) for r in current))
        result[key] = dict(removed=int(drop.sum()), output_sha256=file_hash(path))
    return result


def experiment(data, cache, visual):
    root = source(data, "frcnn")
    calibration = json.loads((visual / "calibration.json").read_bytes())
    if calibration["train"] != TRAIN or calibration["held_out"] != TEST or set(TRAIN) & set(TEST):
        raise ValueError("Unexpected calibration split")
    first = json.loads((TRIALS / "risk_models.json").read_bytes())
    risk_run = json.loads((TRIALS / "frcnn.json").read_bytes())
    run = archive("frcnn")
    models = calibration["models"]
    train = [sample(n, cache, visual, root, run, risk_run, first)[:2] for n in TRAIN]
    x, y = (np.concatenate(v) for v in zip(*train, strict=True))
    rules = {k: cutoff(model, x, y) for k, model in models.items()}
    meta = {name: replay(name, cache, visual, models, rules) for name in TEST}
    control = json.loads((RESULTS / "ocsort_control.json").read_bytes())
    for name in TEST:
        path = visual / "control/ocsort/data" / (name + ".txt")
        if file_hash(path) != control["sequences"][name]["output_sha256"]["ocsort"]:
            raise ValueError("Regenerate the pinned control")
    options = dict(include_tp=True, include_frag=True)
    original = evaluate(root, cache, TEST, ["original"], **options)["original"]
    reference = evaluate(root, visual / "control", TEST, ["ocsort"], **options)["ocsort"]
    scores = evaluate(root, visual, TEST, list(models), **options)
    paired = {}
    for name in TEST:
        before = trace(root, cache, name, "original", "MOT17")
        after = trace(root, visual, name, "risk_visual", "MOT17")
        paired[name] = changes(before, after, same_tracker=True)
    return dict(train=TRAIN, held_out=TEST, rules=rules, sequences=meta, merged=original,
                visual_vs_original=paired,
                ocsort=reference, scores=scores, failures=decision(scores, original, reference),
                calibration_sha256=file_hash(visual / "calibration.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = experiment(args.data, args.cache, args.visual)
    (args.visual / "transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(result["rules"], result["failures"])


if __name__ == "__main__":
    main()
