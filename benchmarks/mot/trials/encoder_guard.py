"""Exploratory bounded-velocity observer on the same nominal synthetic belt inputs."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from ..evaluate import evaluate
from ..run import write_frame
from .encoder import FPS, SEEDS, SPEEDS, TRACKERS, replay, samples, scene

CONDITIONS = ("encoder", "stale", "noisy", "loss")


def observe(packets, fps=FPS):
    """Yield estimated cumulative mm, hiding missing data only for this stress test.

    One-way belt with a known speed bound. Predict from the previous velocity
    for at most half a second of missing or stale packets. A fresh reading
    corrects position by at most 6 mm. The raw timestamps remain essential
    for operational freshness checks.
    """
    if not isfinite(fps) or fps <= 0:
        raise ValueError("Expected a positive frame rate")
    position = None
    velocity = 0.
    last = -1
    for t, packet in enumerate(packets):
        if packet is not None and packet[0] > t:
            raise ValueError("Cannot use future encoder packets")
        if position is not None:
            if t - last > .5 * fps:
                velocity = 0.
            position += velocity / fps
        if packet is not None and packet[0] == t:
            if not isfinite(packet[1]):
                raise ValueError("Expected a finite encoder position")
            last = t
            if position is None:
                position = packet[1]
            residual = max(-12., min(12., packet[1] - position))
            position += .5 * residual
            velocity = max(0., min(400., velocity + .25 * fps * residual))
        yield None if position is None else (t, position)


def run(root, reference):
    names = []
    trackers = [f"{name}_{mode}" for name in TRACKERS for mode in CONDITIONS]
    for speed in SPEEDS:
        for seed in SEEDS:
            name = f"belt-{speed}-{seed}"
            names.append(name)
            frames, travel = scene(seed, speed, False)
            digest = sha256()
            folder = root / name
            (folder / "gt").mkdir(parents=True)
            (folder / "seqinfo.ini").write_text(f"[Sequence]\nseqLength={len(frames)}\n")
            with (folder / "gt/gt.txt").open("w") as out:
                for i, (labels, _, rows) in enumerate(frames, 1):
                    digest.update(rows.astype("<f8").tobytes() + b"\n")
                    for k, (x, y, a, b) in labels.items():
                        out.write(f"{i},{k},{x+1:.6f},{y+1:.6f},{a-x:.6f},{b-y:.6f},1,1,1\n")
            if reference["detections_sha256"][name] != digest.hexdigest():
                raise ValueError(f"Input mismatch for {name}")
            for mode in CONDITIONS:
                packets = list(observe(samples(seed, mode, speed, travel)))
                for tracker in TRACKERS:
                    key = f"{tracker}_{mode}"
                    path = root / key / "data"
                    path.mkdir(parents=True, exist_ok=True)
                    outputs = replay(tracker, mode, frames, packets)
                    with (path / f"{name}.txt").open("w") as out:
                        for i, rows in enumerate(outputs, 1):
                            write_frame(out, i, rows)
            print(name, flush=True)
    scores = evaluate(root, root, names, trackers, include_tp=True, include_frag=True)
    for key in trackers:
        pooled = scores[key]["COMBINED_SEQ"]
        old = reference["scores"][key]
        if pooled["TP"] + pooled["FN"] != old["TP"] + old["FN"]:
            raise ValueError("Ground-truth counts differ")
        print(key, {m: (round(old[m], 3), round(pooled[m], 3))
                    for m in ("TP", "FP", "IDSW", "IDF1", "HOTA")})
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=Path(__file__).parent / "results/encoder.json")
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/encoder_guard.json"))
    args = parser.parse_args()
    source = args.reference.read_bytes()
    with TemporaryDirectory() as folder:
        scores = run(Path(folder), json.loads(source)["nominal"])
    report = dict(dataset="Synthetic conveyor nominal", reference_sha256=sha256(source).hexdigest(),
                  alpha=.5, beta=.25, max_velocity_mm_s=400, clip_mm=12, max_gap_s=.5, scores=scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
