"""Score complete streams. No labels enter crop selection or output decisions."""

import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.nanodet import MODEL_SHA256
from examples.connectors.yolox import YOLOX_SHA

from ..dense import check_inputs
from ..evaluate import evaluate
from ..evidence import local_failures, reference_failures
from ..run import SEQUENCES, file_hash, write_frame
from ..setup_baselines import COMMITS
from ..trials.budget import Shortlist
from ..trials.paired import changes, trace
from ..trials.streams import DEFAULT, archive, frames, source
from .extract import OUTPUT, PARTS, inputs, group
from .policy import METHODS, Policies
from .semantic import HOG_SHA256

RESULTS = Path(__file__).with_name("results")
POOLED = "COMBINED_SEQ"


def read_features(folder, name, length, fps, n):
    arrays = []
    hashes = {}
    image_hash = None
    for part, columns in zip(PARTS, (5, 4), strict=True):
        path = folder / f"{name}.{part}.npy"
        record = json.loads(path.with_suffix(".json").read_bytes())
        if (record["name"] != name or record["frames"] != length or record["fps"] != fps
                or record["rows"] != n or record["queries"] != n // 5
                or (image_hash is not None and record["jpeg_sha256"] != image_hash)
                or record["features_sha256"] != file_hash(path)):
            raise ValueError(f"Inconsistent {part} evidence for {name}")
        image_hash = record["jpeg_sha256"]
        hashes[part] = record["features_sha256"]
        data = np.load(path)
        support = data[:, :1] if part == "zoom" else data
        if data.shape != (n, columns) or np.any((support < 0) | (support > 1)):
            raise ValueError("Invalid visual evidence")
        arrays.append(data)
    return *arrays, dict(jpeg_sha256=image_hash, features_sha256=hashes)


def emit(cache, visual, name):
    width, height, fps, length, rows, risk = inputs(cache, name)
    zoom, other, info = read_features(visual, name, length, fps, len(rows))
    paths = {m: visual / m / "data" / (name + ".txt") for m in METHODS}
    policy, budget = Policies(), Shortlist(5)
    removed, moved = dict.fromkeys(METHODS, 0), dict.fromkeys(METHODS, 0)
    start = 0
    with ExitStack() as stack:
        files = {}
        for method, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[method] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        for t, current in enumerate(frames(rows, length), 1):
            end = start + len(current)
            p, z, o = risk[start:end], zoom[start:end], other[start:end]
            selected = np.zeros(len(p), dtype=bool)
            selected[budget.update(p)] = True
            if not np.isnan(z[~selected]).all() or not np.isnan(o[~selected]).all():
                raise ValueError("Evidence exceeds the causal budget")
            for method, (keep, boxes) in policy.update(current, p, z, o).items():
                removed[method] += int((~keep).sum())
                moved[method] += int(np.sum(keep & np.any(boxes != current[:, 2:6], axis=1)))
                write_frame(files[method], t,
                            ((*b, k) for b, k in zip(boxes[keep], current[keep, 1], strict=True)))
            start = end
    return dict(**info, frames=length, width=width, height=height, fps=fps,
                rows=len(rows), queries=len(rows)//5, removed=removed, adjusted=moved,
                output_sha256={k: file_hash(p) for k, p in paths.items()})


def references(names):
    g = group(names[0])
    originals = archive(g)["scores"]["original"]
    if names == SEQUENCES:
        run = json.loads((RESULTS / "ocsort_control.json").read_bytes())
        if run["commit"] != COMMITS["ocsort"]:
            raise ValueError("Unexpected OC-SORT revision")
        return originals, run["scores"]["ocsort"]
    if g != "dense" or len(names) != 1:
        raise ValueError("Use all seven FRCNN videos or one complete dense sequence")
    name = names[0]
    run = json.loads((RESULTS.parents[1] / "robustness_results.json").read_bytes())
    prior = run["groups"]["mot20"]
    if run["commits"]["ocsort"] != COMMITS["ocsort"]:
        raise ValueError("Unexpected OC-SORT revision")
    for field in ("detector_sha256", "labels_sha256", "metadata_sha256"):
        if prior["sequences"][name][field] != archive(g)["sequences"][name][field]:
            raise ValueError("Dense comparison input changed")
    reference = prior["scores"]["ocsort"][name]
    return ({name: originals[name], POOLED: originals[name]}, {name: reference, POOLED: reference})


def decision(scores, baseline, control):
    return {k: dict(vs_merged=local_failures(v, baseline),
                    vs_ocsort=reference_failures(v[POOLED], {"ocsort": control[POOLED]}))
            for k, v in scores.items()}


def experiment(names, data, cache, visual):
    g = group(names[0])
    root = source(data, g)
    original, control = references(names)
    source_meta = archive(g)["sequences"]
    check_inputs(root, {n: source_meta[n] for n in names}, names)
    meta = {n: emit(cache, visual, n) for n in names}
    benchmark = names[0][:5]
    scores = evaluate(root, visual, names, METHODS, benchmark=benchmark, include_tp=True, include_frag=True)
    paired = {k: {} for k in ("guarded", "combined")}
    for name in names:
        old = trace(root, cache, name, "original", benchmark)
        if any(original[name][k] != v for k, v in old.counts.items()):
            raise ValueError("Original assignment changed")
        for method, contrasts in paired.items():
            new = trace(root, visual, name, method, benchmark)
            if any(scores[method][name][k] != v for k, v in new.counts.items()):
                raise ValueError("Unexpected assignment totals")
            contrasts[name] = changes(old, new, same_tracker=True)
    for rows in paired.values():
        rows[POOLED] = {k: sum(v[k] for v in rows.values()) for k in rows[names[0]]}
    files = ("extract.py", "compare.py", "continuity.py", "ink.py", "semantic.py", "zoom.py", "policy.py")
    return dict(split="train", lookahead=0, query_interval=5,
                packages=dict(opencv=cv2.__version__, **{k: version(k) for k in
                              ("numpy", "covryn", "trackeval", "onnxruntime", "scipy")}),
                weights_sha256=dict(zoom=YOLOX_SHA, nano=MODEL_SHA256, hog=HOG_SHA256),
                source_sha256={f: file_hash(RESULTS.parent / f) for f in files},
                ocsort_commit=COMMITS["ocsort"], sequences=meta, baseline=original, ocsort=control,
                scores=scores, paired=paired, failures=decision(scores, original, control))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("frcnn", "MOT20-01", "MOT20-02"), required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--require-win", choices=METHODS)
    args = parser.parse_args()
    names = SEQUENCES if args.group == "frcnn" else [args.group]
    report = experiment(names, args.data, args.cache, args.visual)
    path = args.visual / f"{args.group}.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for k, scores in report["scores"].items():
        print(k, scores[POOLED])
    if args.require_win:
        failures = report["failures"][args.require_win]
        if any(failures.values()):
            raise SystemExit("\n".join(failures["vs_merged"] + failures["vs_ocsort"]))


if __name__ == "__main__":
    main()
