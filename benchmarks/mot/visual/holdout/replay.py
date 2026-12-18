"""Write trajectories and a reproducible manifest before any label scoring."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from ...baselines import build_tracker
from ...run import SEQUENCES, file_hash, load_frames, write_frame
from ...setup_baselines import COMMITS
from ...trials.streams import DEFAULT, archive, frames
from ..compare import RESULTS
from ..extract import OUTPUT
from ..repairs.experiment import emit, features
from .inputs import CACHE, SCENES, check, digest
from .policy import METHODS, PRIMARY, Comparison

GROUPS = {"frcnn": ("MOT17", SEQUENCES), "mot15": ("MOT15", list(SCENES))}


def expect(stats, key, checksum):
    if stats[key]["output_sha256"] != checksum:
        raise ValueError(f"Failed to reproduce {key}")


def replay(name, *, root, cache, visual, out, group):
    if group == "mot15":
        spec = SCENES[name]
        with np.load(out / (name + ".npz"), allow_pickle=False) as data:
            blocks = dict(data)
        if digest(blocks) != spec["arrays_sha256"]:
            raise ValueError(f"Unverified visual inputs or OC-SORT outputs for {name}")
        stream = (*(spec[k] for k in ("width", "height", "fps", "frames")),
                  *(blocks[k] for k in ("rows", "risk", "zoom", "other")))
        control = (frame[:, 1:] for frame in frames(blocks["ocsort"], spec["frames"]))
    else:
        spec = archive(group)["sequences"][name]
        confirmation = json.loads((RESULTS / "frcnn_confirm.json").read_bytes())["sequences"][name]
        stream = features(cache, visual, name, confirmation)
        width, height, fps, length = stream[:4]
        path = root / name / "det/det.txt"
        check(path, spec["detector_sha256"])
        oc = build_tracker("ocsort", fps, width, height)
        control = (oc(frame) for frame in load_frames(path, length))

    target = out / group
    stats, positions = emit(target, name, stream, factory=Comparison, methods=METHODS)
    reference = target / "ocsort/data" / (name + ".txt")
    reference.parent.mkdir(exist_ok=True, parents=True)
    with reference.open("w", encoding="ascii", newline="\n") as f:
        for t, frame in enumerate(control, 1):
            write_frame(f, t, frame)
    stats["ocsort"] = dict(output_sha256=file_hash(reference))
    if group == "frcnn":
        prior = json.loads((RESULTS.parent / "repairs/results/frcnn.json").read_bytes())
        oc_record = json.loads((RESULTS / "ocsort_control.json").read_bytes())
        if oc_record["commit"] != COMMITS["ocsort"]:
            raise ValueError("OC-SORT version changed")
        expect(stats, "ocsort", oc_record["sequences"][name]["output_sha256"]["ocsort"])
        expect(stats, "merged", spec["output_sha256"]["original"])
        expect(stats, "majority", confirmation["output_sha256"]["majority"])
        for key in ("disputed", "cautious"):
            expect(stats, key, prior["sequences"][name][key]["output_sha256"])
    print("Replayed", name, flush=True)
    return dict(stats=stats, positions=positions, observations=len(stream[4]),
                queries=len(stream[4]) // 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path, default=Path("data/MOT17/train"),
                        help="MOT17 train folder for the development control")
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    benchmark, names = GROUPS[args.group]
    job = partial(replay, root=args.root, cache=args.cache, visual=args.visual,
                  out=args.out, group=args.group)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        sequences = dict(zip(names, pool.map(job, names), strict=True))
    record = dict(benchmark=benchmark, primary=PRIMARY, ocsort=COMMITS["ocsort"], sequences=sequences)
    path = args.out / args.group / "manifest.json"
    path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii"))
    print(args.group, file_hash(path))


if __name__ == "__main__":
    main()
