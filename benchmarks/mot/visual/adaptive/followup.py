"""Post-hoc DanceTrack replay. Only change which overlapping boxes damp a correction."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ...run import file_hash, write_frame
from ...trials.risk import _iou
from ...trials.streams import frames
from ..holdout.inputs import check, digest
from ..holdout.score import per_video
from ..returning.calibrate import MODEL
from ..returning.score import audit, measure
from .features import CACHE, HERE, specs
from .learned import WEIGHTS
from .replay import factory

GROUP = "dance_new"
NAMES = ("dancetrack0073", "dancetrack0034")
CONTROLS = ("merged", "unchanged_box", "unrestricted", "adaptive")


def directional(boxes, proposals):
    """Damp only when the proposal would increase overlap with that peer."""
    if not len(boxes):
        return boxes.copy()
    before = _iou(boxes[:, None], boxes)
    after = _iou(proposals[:, None], boxes)
    np.fill_diagonal(before, 0.)
    conflict = np.where(after > before, before, 0.).max(axis=1)
    fraction = np.clip(1. - 2. * conflict, 0., 1.)
    return boxes + fraction[:, None] * (proposals - boxes)


def fingerprint(obj):
    encoded = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(encoded).hexdigest()


def replay(name, info, expected, cache, out):
    with np.load(cache / (name + ".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    features = np.load(cache / (name + ".features.npy"), allow_pickle=False)
    if (digest(data) != expected["arrays_sha256"]
            or digest({"features": features}) != expected["descriptor_sha256"]):
        raise ValueError(f"Changed evidence for {name}")
    policy = factory(GROUP, info)
    paths = {k: out / k / "data" / (name + ".txt") for k in (*CONTROLS, "ocsort", "directional")}
    pos = changed = emitted = 0
    with ExitStack() as stack:
        files = {}
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[key] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        length = info["frames"]
        pairs = zip(frames(data["rows"], length), frames(data["ocsort"], length), strict=True)
        for t, (rows, oc) in enumerate(pairs, 1):
            write_frame(files["ocsort"], t, oc[:, 1:])
            sl = slice(pos, pos + len(rows))
            pos = sl.stop
            reports = policy.update(rows, data["risk"][sl], data["zoom"][sl],
                                    data["other"][sl], features[sl])
            for key in CONTROLS:
                report = reports[key]
                if len(report.predictions):
                    raise ValueError("Expected observed reports only")
                write_frame(files[key], t, ((*b, k) for b, k in
                            zip(report.boxes[report.keep], rows[report.keep, 1], strict=True)))
            primary = reports["adaptive"]
            boxes = directional(rows[:, 2:6], reports["unrestricted"].boxes)
            keep = primary.keep
            emitted += int(keep.sum())
            changed += int((keep & (abs(boxes - primary.boxes) > 1e-7).any(axis=1)).sum())
            write_frame(files["directional"], t, ((*b, k) for b, k in
                        zip(boxes[keep], rows[keep, 1], strict=True)))
    for key in (*CONTROLS, "ocsort"):
        check(paths[key], expected["output_sha256"][key])
    return dict(emitted=emitted, changed=changed, frames=length,
                output_sha256={k: file_hash(p) for k, p in paths.items()})


def run(root, cache, out):
    saved = json.loads((HERE / "results/dance_new.json").read_bytes())
    lock = json.loads((HERE / "lock.json").read_bytes())[GROUP]
    manifest = {k: saved[k] for k in ("group", "primary", "detector", "ocsort",
                                      "weights_sha256", "risk_sha256", "sources_sha256", "sequences")}
    spec = specs(GROUP)
    if fingerprint(manifest) != lock or fingerprint(spec) != manifest["sources_sha256"]:
        raise ValueError("Prior experiment or source specification changed")
    check(WEIGHTS, manifest["weights_sha256"])
    check(MODEL, manifest["risk_sha256"])
    records = {n: replay(n, spec[n], manifest["sequences"][n], cache, out) for n in NAMES}
    for name in NAMES:
        check(root / name / "gt/gt.txt", spec[name]["labels_sha256"])
        check(root / name / "seqinfo.ini", spec[name]["metadata_sha256"])
    scores, runs = {}, {}
    for key in ("ocsort", "adaptive", "directional"):
        scores[key], runs[key] = measure(key, root=root, target=out, group=GROUP, names=NAMES)
    failures = {ref: per_video(scores["directional"], scores[ref]) for ref in ("adaptive", "ocsort")}
    return dict(post_hoc=True, lookahead=0, reference_sha256=lock, sequences=records,
                scores=scores, vs_adaptive=audit(runs["adaptive"], runs["directional"], NAMES),
                failed_checks=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--cache", type=Path, default=CACHE / GROUP)
    parser.add_argument("--out", type=Path, default=CACHE / "directional.json")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = run(args.root, args.cache, Path(folder))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
    print(result["failed_checks"])
