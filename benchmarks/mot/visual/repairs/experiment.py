"""Replay all repairs, then score frozen trajectories with the pinned evaluator."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from ...dense import check_inputs
from ...evaluate import evaluate
from ...run import SEQUENCES, file_hash, write_frame
from ...trials.paired import trace
from ...trials.streams import DEFAULT, archive, frames, source
from ..compare import POOLED, RESULTS, decision, read_features, references
from ..extract import OUTPUT, group, inputs
from .cohort import audit, diagnose
from .policy import METHODS, Repair


def features(cache, visual, name, record):
    width, height, fps, length, rows, risk = inputs(cache, name)
    z, other, info = read_features(visual, name, length, fps, len(rows))
    if any(record[k] != v for k, v in info.items()):
        raise ValueError(f"Image or feature hashes differ on {name}")
    return width, height, fps, length, rows, risk, z, other


def emit(out, name, features, *, factory=Repair, methods=METHODS):
    width, height, fps, length, rows, risk, z, other = features
    engine = factory(width, height, fps, scored=group(name) == "frcnn")
    paths = {k: out / k / "data" / (name + ".txt") for k in methods}
    counters = {k: dict(withheld=0, adjusted=0, predicted=0) for k in methods}
    positions = {k: [] for k in methods}
    written = dict.fromkeys(methods, 0)
    with ExitStack() as stack:
        files = {}
        for k, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[k] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        start = 0
        for t, current in enumerate(frames(rows, length), 1):
            sl = slice(start, start + len(current))
            result = engine.update(current, risk[sl], z[sl], other[sl])
            if result.keys() != paths.keys():
                raise ValueError("Incomplete policy comparison")
            for key, report in result.items():
                keep, pred = report.keep, report.predictions
                boxes, ids = report.boxes[keep], current[keep, 1]
                counters[key]["withheld"] += int((~keep).sum())
                counters[key]["adjusted"] += int(np.any(boxes != current[keep, 2:6], axis=1).sum())
                counters[key]["predicted"] += len(pred)
                output = [(*b, k) for b, k in zip(boxes, ids, strict=True)]
                first = written[key] + len(output)
                positions[key].extend(range(first, first + len(pred)))
                output.extend((*p[1:], p[0]) for p in pred)
                write_frame(files[key], t, output)
                written[key] += len(output)
            start = sl.stop
    for key, path in paths.items():
        counters[key]["output_sha256"] = file_hash(path)
    return counters, positions


def totals(records, names):
    return {k: sum(records[n][k] for n in names) for k in records[names[0]]}


def verified(root, folder, name, method, scores, digest):
    path = folder / method / "data" / (name + ".txt")
    if file_hash(path) != digest:
        raise ValueError(f"{method} trajectory changed on {name}")
    run = trace(root, folder, name, method, name[:5])
    if any(scores[k] != v for k, v in run.counts.items()):
        raise ValueError(f"{method} assignment mismatch on {name}")
    return run


def preservation(paired):
    """A new TP on a different person cannot pay for a lost observation."""
    failures = []
    if paired["restored_triplets"] != paired["cohort"]:
        failures.append("incomplete triplets")
    for k in ("new_isolated", "lost", "changed_id", "people_worse_IDSW", "people_worse_Frag"):
        if paired[k]:
            failures.append(f"{k} = {paired[k]}")
    return failures


def run(label, data, cache, visual, out):
    names = SEQUENCES if label == "frcnn" else [label]
    g = group(names[0])
    root = source(data, g)
    base, control = references(names)
    records = archive(g)["sequences"]
    check_inputs(root, {n: records[n] for n in names}, names)
    prior = RESULTS / f"{label}_confirm.json"
    confirm = json.loads(prior.read_bytes())
    meta, positions, stream = {}, {}, {}
    for n in names:
        stream[n] = features(cache, visual, n, confirm["sequences"][n])
        meta[n], positions[n] = emit(out, n, stream[n])
    scores = evaluate(root, out, names, METHODS, benchmark=names[0][:5],
                      include_tp=True, include_frag=True)
    failures = decision(scores, base, control)
    paired = {k: {} for k in ("grace", *METHODS)}
    diagnosis = {}
    for n in names:
        old = verified(root, cache, n, "original", base[n], records[n]["output_sha256"]["original"])
        def prior_run(method):
            return verified(root, visual, n, method, confirm["scores"][method][n],
                            confirm["sequences"][n]["output_sha256"][method])
        majority = prior_run("majority")
        paired["grace"][n] = audit(old, majority, prior_run("grace"))
        diagnosis[n] = diagnose(old, majority, *stream[n][4:])
        for key in METHODS:
            stat = meta[n][key]
            candidate = verified(root, out, n, key, scores[key][n], stat["output_sha256"])
            paired[key][n] = audit(old, majority, candidate)
            # Row-level classification after CLEAR reassignment differs from net gain.
            pred = candidate.status[positions[n][key]]
            stat["prediction_TP"] = int((pred == 1).sum())
            stat["prediction_FP"] = int((pred == 0).sum())
            stat["prediction_ignored"] = int((pred < 0).sum())
        print("Audited", n, flush=True)
    diagnosis[POOLED] = totals(diagnosis, names)
    for records in paired.values():
        records[POOLED] = totals(records, names)
    for key in METHODS:
        failures[key]["preservation"] = preservation(paired[key][POOLED])
        if key + "_observed" in scores:
            failures[key]["without_predictions"] = failures[key + "_observed"]["vs_merged"]
    return dict(group=label, split="train", exploratory=True, lookahead=0,
                confirmation_sha256=file_hash(prior), baseline=base, ocsort=control, scores=scores,
                failures=failures, diagnosis=diagnosis, paired=paired, sequences=meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("frcnn", "MOT20-01", "MOT20-02"), required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=OUTPUT / "repairs")
    parser.add_argument("--require-win", choices=METHODS)
    args = parser.parse_args()
    result = run(args.group, args.data, args.cache, args.visual, args.out)
    target = args.out / (args.group + ".json")
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for k, scores in result["scores"].items():
        print(k, scores[POOLED], result["failures"][k], flush=True)
    if args.require_win and any(result["failures"][args.require_win].values()):
        raise SystemExit(f"{args.require_win} failed. See {target} for details.")


if __name__ == "__main__":
    main()
