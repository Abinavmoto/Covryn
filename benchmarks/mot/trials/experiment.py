"""Run the frozen camera policies, then check coverage, continuity and FP counts."""

import argparse
from configparser import ConfigParser
from importlib.metadata import version
import json
from pathlib import Path

from ..dense import check_inputs
from ..evaluate import evaluate
from ..evidence import GROUPS, local_failures, reference_failures, write_report
from ..run import file_hash
from ..setup_baselines import COMMITS
from .assessment import audit
from .forecast import METHODS, RESULTS, run
from .streams import ARCHIVES, DEFAULT, archive, source


def verify(group, data, cache, sequences):
    baseline = archive(group)
    root = source(data, group)
    check_inputs(root, baseline["sequences"], GROUPS[group])
    if list(sequences) != GROUPS[group] or baseline["references"]["commits"] != COMMITS:
        raise ValueError("Sequence order or tracker revisions changed")
    for name, record in sequences.items():
        original = baseline["sequences"][name]["output_sha256"]["original"]
        meta = json.loads((cache / (name + ".json")).read_bytes())
        cfg = ConfigParser()
        cfg.read(root / name / "seqinfo.ini", encoding="utf-8")
        for key, field in zip(("width", "height", "fps", "frames"),
                              ("imWidth", "imHeight", "frameRate", "seqLength"), strict=True):
            if meta[key] != cfg["Sequence"].getint(field):
                raise ValueError(f"Cache metadata mismatch on {name}")
        files = {
            cache / "original/data" / (name + ".txt"): original,
            cache / (name + ".npy"): record["features_sha256"],
            cache / (name + ".risk.npy"): record["risk_sha256"],
            **{cache / k / "data" / (name + ".txt"): record["trajectories"][k] for k in METHODS},
        }
        if record["original_sha256"] != original or any(file_hash(p) != sha for p, sha in files.items()):
            raise ValueError(f"Changed trajectory or input for {name}")


def report(group, sequences, scores, diagnostics):
    baseline = archive(group)
    original = baseline["scores"]["original"]
    reference = baseline["references"]["pooled"]["ocsort"]
    expected = set(original)
    if (set(scores) != set(METHODS) or any(set(t) != expected for t in scores.values())
            or set(diagnostics) != expected or list(sequences) != GROUPS[group]):
        raise ValueError("Missing or unexpected trials")
    for name, row in diagnostics.items():
        new = scores["joint"][name]
        old = original[name]
        pair = row["paired"]
        if (any(new[k] != v for k, v in row["joint_counts"].items())
                or old["TP"] != pair["retained"] + pair["lost"]
                or new["TP"] != pair["retained"] + pair["gained"]
                or row["review"]["original_fp"] != old["FP"]
                or any(new[k] - old[k] != pair["added_" + k] - pair["removed_" + k]
                       for k in ("IDSW", "Frag"))):
            raise ValueError(f"Paired audit mismatch on {name}")
    checks = {
        k: dict(vs_original=local_failures(scores[k], original),
                vs_observed=local_failures(scores[k], baseline["scores"]["observed"]),
                vs_ocsort=reference_failures(scores[k]["COMBINED_SEQ"], {"ocsort": reference}))
        for k in METHODS
    }
    files = ("streams.py", "forecast.py", "risk.py", "perspective.py", "adaptive.py",
             "train_risk.py", "labels.py", "paired.py", "assessment.py", "results/risk_models.json")
    return dict(group=group, split="train", lookahead=0, external_sensors=False,
                packages={k: version(k) for k in baseline["packages"]},
                archive_sha256=file_hash(ARCHIVES / (group + ".json")),
                source_sha256={f: file_hash(RESULTS.parent / f) for f in files},
                baseline=original["COMBINED_SEQ"], observed=baseline["scores"]["observed"]["COMBINED_SEQ"],
                ocsort=reference, ocsort_commit=COMMITS["ocsort"], sequences=sequences, scores=scores,
                joint_vs_original=diagnostics, failures=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--method", choices=METHODS, default="joint")
    parser.add_argument("--check", action="store_true", help="Require improvement over merged Covryn")
    parser.add_argument("--require-win", action="store_true", help="Also require beating OC-SORT")
    args = parser.parse_args()
    group, cache = args.group, args.cache
    sequences = run(cache, group)
    verify(group, args.data, cache, sequences)
    names = GROUPS[group]
    scores = evaluate(source(args.data, group), cache, names, list(METHODS),
                      benchmark=names[0][:5], include_tp=True, include_frag=True)
    result = report(group, sequences, scores, audit(group, args.data, cache))
    write_report(result, cache)
    failure = result["failures"][args.method]
    reasons = failure["vs_original"] + (failure["vs_ocsort"] if args.require_win else [])
    if (args.check or args.require_win) and reasons:
        raise SystemExit("\n".join(reasons))


if __name__ == "__main__":
    main()
