"""Post-hoc ablation. Remove only symmetric interior widening on both splits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from ...dense import check_inputs
from ...evaluate import evaluate
from ...run import file_hash
from ...trials.paired import trace
from ...trials.streams import DEFAULT, archive
from ..compare import POOLED, RESULTS
from ..extract import OUTPUT
from ..repairs.experiment import emit, features, totals
from .cohorts import audit
from .inputs import CACHE, ROOT, SCENES, check, digest
from .policy import Comparison, PRIMARY
from .replay import GROUPS
from .score import LOCK

VARIANT = "original_width"


class WidthControl(Comparison):
    def update(self, rows, risk, zoom, other):
        primary = super().update(rows, risk, zoom, other)[PRIMARY]
        span = rows[:, 4:6] - rows[:, 2:4]
        margins = np.minimum(rows[:, 8:10], self.reference.extent - rows[:, 10:12])
        interior = (margins > .05 * span).all(axis=1)
        boxes = primary.boxes
        center = (boxes[interior, 0] + boxes[interior, 2]) / 2
        boxes[interior, 0] = center - span[interior, 0] / 2
        boxes[interior, 2] = center + span[interior, 0] / 2
        return {VARIANT: primary}


def emit_control(name, *, target, group, out):
    if group == "mot15":
        with np.load(out / (name + ".npz"), allow_pickle=False) as data:
            blocks = dict(data)
        spec = SCENES[name]
        if digest(blocks) != spec["arrays_sha256"]:
            raise ValueError("MOT15 features changed")
        stream = (*(spec[k] for k in ("width", "height", "fps", "frames")),
                  *(blocks[k] for k in ("rows", "risk", "zoom", "other")))
    else:
        record = json.loads((RESULTS / "frcnn_confirm.json").read_bytes())["sequences"][name]
        stream = features(DEFAULT, OUTPUT, name, record)
    stats, _ = emit(target, name, stream, factory=WidthControl, methods=(VARIANT,))
    return stats[VARIANT]


def compare(name, *, benchmark, target, root):
    runs = [trace(root, target, name, key, benchmark)
            for key in ("merged", "majority", "disputed", VARIANT)]
    return audit(*runs)


def run(group, root, out, workers):
    benchmark, names = GROUPS[group]
    target = out / group
    path = target / "manifest.json"
    check(path, LOCK[group])
    original = json.loads(path.read_bytes())["sequences"]
    for name in names:
        for key in ("merged", "majority", "disputed"):
            check(target / key / "data" / (name + ".txt"),
                  original[name]["stats"][key]["output_sha256"])
    config = SCENES if group == "mot15" else archive(group)["sequences"]
    check_inputs(root, {n: config[n] for n in names}, names)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        job = partial(emit_control, target=target, group=group, out=out)
        stats = dict(zip(names, pool.map(job, names), strict=True))
        score = evaluate(root, target, names, [VARIANT], benchmark=benchmark,
                         include_tp=True, include_frag=True)[VARIANT]
        inspect = partial(compare, benchmark=benchmark, target=target, root=root)
        paired = dict(zip(names, pool.map(inspect, names), strict=True))
    paired[POOLED] = totals(paired, names)
    return dict(post_hoc=True, lookahead=0, manifest_sha256=file_hash(path), variant=VARIANT,
                sequences=stats, scores=score, paired=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mot15", type=Path, default=ROOT)
    parser.add_argument("--frcnn", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    results = {g: run(g, getattr(args, g), args.out, args.workers) for g in GROUPS}
    (args.out / "width.json").write_bytes(
        (json.dumps(results, indent=2, allow_nan=False) + "\n").encode("ascii"))
