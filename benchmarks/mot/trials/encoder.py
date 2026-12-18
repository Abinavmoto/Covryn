"""Synthetic fixed-camera conveyor. Measure a sensor intervention for two frozen trackers."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from covryn import MultiObjectTracker

from ..baselines import build_tracker
from ..evaluate import evaluate
from ..run import covryn_updates, write_frame
from ..setup_baselines import COMMITS

WIDTH, HEIGHT, FPS, FRAMES = 1280, 480, 25, 160
PX_PER_MM = 2.
SEEDS = (3, 19, 41, 71)
SPEEDS = (120, 300)  # mm/s
MODES = ("camera", "encoder", "constant", "biased", "noisy", "stale", "loss", "offline")
TRACKERS = ("covryn", "ocsort")


class BeltFrame:
    """Translate fixed-camera boxes into the belt frame and back, one update at a time.

    The encoder sample is (acquisition frame, cumulative mm). Assume a
    synchronized counter, an unwrapped encoder and a flat, calibrated belt.
    Hold the last displacement on missing or out-of-date readings. A fresh
    reading after a long outage can therefore cause a discontinuity.
    """

    def __init__(self, update, px_per_mm):
        if not np.isfinite(px_per_mm) or px_per_mm <= 0:
            raise ValueError("Expected a positive calibration")
        self.update = update
        self.px_per_mm = px_per_mm
        self.frame = 0
        self.origin = None
        self.displacement = 0.
        self.held = 0

    def __call__(self, rows, sample):
        if sample is None or sample[0] < self.frame:
            self.held += 1
        elif sample[0] != self.frame or not np.isfinite(sample[1]):
            raise ValueError("Expected a synchronous finite reading")
        else:
            if self.origin is None:
                self.origin = sample[1]
            self.displacement = (sample[1] - self.origin) * self.px_per_mm
        # OC-SORT uses negative sums as a sentinel. Fixed headroom exceeds
        # the maximum travel for this experiment. Never derive it from future data.
        shift = 8192. - self.displacement
        translated = rows.copy()
        translated[:, (0, 2)] += shift
        if np.any(translated[:, 0] < 0):
            raise ValueError("Travel exceeds the fixed coordinate range")
        result = self.update(translated).copy()
        result[:, (0, 2)] -= shift
        self.frame += 1
        return result


def scene(seed, speed, slip):
    """Return camera records and physical travel. Label IDs never enter tracker updates."""
    rng, part, detector, clutter = map(np.random.default_rng, np.random.SeedSequence(seed).spawn(4))
    t = np.arange(FRAMES)
    scale = np.ones(FRAMES)
    for start in [40, 101]:
        stop = start + rng.integers(-6, 7)
        duration = rng.integers(8, 15)
        scale *= np.clip(np.maximum(stop - t, t - stop - duration) / 3., 0., 1.)
    travel = np.cumsum(scale * speed / FPS)
    travel -= travel[0]
    # Two lanes of separated cartons. Each carton can lag the belt by a
    # bounded amount starting at a different point. The encoder sees only belt travel.
    lane = np.arange(-4000, WIDTH, 190)
    x0 = np.tile(lane, 2) + rng.uniform(-8, 8, 2 * len(lane))
    y = np.repeat([130., 350.], len(lane)) + rng.uniform(-8, 8, len(x0))
    onset = (part.uniform(300, 900, len(x0)) - x0) / PX_PER_MM
    rate = part.uniform(.4, 1., len(x0))
    cap = part.uniform(.5, 1., len(x0)) * (40 if slip else 2)
    frames = []
    for i, mm in enumerate(travel):
        x = x0 + PX_PER_MM * (mm - np.clip((mm - onset) * rate, 0., cap))
        visible = np.flatnonzero((x >= 48) & (x <= WIDTH - 48))
        labels = {int(k + 1): (x[k] - 40, y[k] - 32, x[k] + 40, y[k] + 32) for k in visible}
        keep = {}
        noise = detector.normal(0, 2., (len(x), 4))
        dropped = detector.random(len(x)) < .04
        scores = detector.uniform(.6, 1., len(x))
        for k, box in labels.items():
            if not dropped[k - 1] and abs(x[k - 1] - 640) > 40:  # guard
                keep[k] = (*np.add(box, noise[k - 1]), scores[k - 1])
        detections = list(keep.values())
        if clutter.random() < .12:
            cx, cy = clutter.uniform([48, 40], [WIDTH - 48, HEIGHT - 40])
            detections.append((cx - 40, cy - 32, cx + 40, cy + 32, .8))
        if i % 40 in range(15, 22):  # stationary background lookalike
            detections.append((825., 208., 905., 272., .82))
        clutter.shuffle(detections)
        rows = np.array(detections, dtype=float).reshape(-1, 5)
        rows.flags.writeable = False
        frames.append((labels, set(keep), rows))
    return frames, travel


def samples(seed, mode, speed, travel):
    """Each mode is applied to exactly the same detections for both trackers."""
    rng = np.random.default_rng([seed, 4001])
    noise = rng.normal(size=FRAMES)
    lost = rng.random(FRAMES) < .15
    for i in range(len(travel)):
        if mode == "offline" or (mode == "loss" and lost[i]):
            yield None
        elif mode == "constant":
            yield i, i * speed / FPS
        else:
            stamp = i - 5 if mode == "stale" and i % 40 in range(20, 32) else i
            reading = travel[stamp] * (1.25 if mode == "biased" else 1.)
            reading += noise[stamp] * (8 if mode == "noisy" else .25)
            yield stamp, round(2 * reading) / 2


def replay(name, mode, frames, packets):
    if name == "covryn":
        tracker = MultiObjectTracker.for_video(width=WIDTH, height=HEIGHT, fps=FPS, shared_motion=True)
        update = covryn_updates(tracker, FPS, 1.)
    else:
        update = build_tracker(name, FPS, WIDTH, HEIGHT)
    if mode == "camera":
        return [update(rows) for _, _, rows in frames]
    adapter = BeltFrame(update, PX_PER_MM)
    outputs = [adapter(rows, sample) for (_, _, rows), sample in zip(frames, packets, strict=True)]
    if adapter.held != sum(s is None or s[0] != i for i, s in enumerate(packets)):
        raise ValueError("Held reading count differs")
    return outputs


def matched(box, tracks):
    """Independent gap diagnostic. Use greatest IoU >= 0.5 at each endpoint."""
    left, top, right, bottom = box
    best, identity = .5, None
    for x, y, x2, y2, key in tracks:
        intersection = max(0, min(right, x2) - max(left, x)) * max(0, min(bottom, y2) - max(top, y))
        overlap = intersection / ((x2 - x) * (y2 - y) + (right - left) * (bottom - top) - intersection)
        if overlap >= best:
            best, identity = overlap, int(key)
    return identity


def gaps(frames, outputs, grace=0):
    previous = {}
    counts = Counter(same=0, changed=0, missed=0)
    for i, ((labels, detected, _), tracks) in enumerate(zip(frames, outputs, strict=True)):
        for k in detected:
            if k in previous:
                j = previous[k]
                if 2 <= i - j - 1 <= 12:
                    a = matched(frames[j][0][k], outputs[j])
                    b = matched(labels[k], tracks)
                    for t in range(i + 1, min(len(frames), i + 1 + grace)):
                        if b is not None or k not in frames[t][0]:
                            break
                        b = matched(frames[t][0][k], outputs[t])
                    counts["missed" if None in (a, b) else "same" if a == b else "changed"] += 1
            previous[k] = i
    return counts


def run(root, slip):
    names, hashes, held, continuity = [], {}, {}, {}
    trackers = [f"{tracker}_{mode}" for tracker in TRACKERS for mode in MODES]
    for speed in SPEEDS:
        for seed in SEEDS:
            name = f"belt-{speed}-{seed}"
            names.append(name)
            frames, travel = scene(seed, speed, slip)
            digest = sha256()
            folder = root / name
            (folder / "gt").mkdir(parents=True, exist_ok=True)
            (folder / "seqinfo.ini").write_text(f"[Sequence]\nseqLength={len(frames)}\n")
            with (folder / "gt/gt.txt").open("w") as out:
                for i, (labels, _, rows) in enumerate(frames, 1):
                    digest.update(rows.astype("<f8").tobytes() + b"\n")
                    for k, (x, y, a, b) in labels.items():
                        out.write(f"{i},{k},{x+1:.6f},{y+1:.6f},{a-x:.6f},{b-y:.6f},1,1,1\n")
            hashes[name] = digest.hexdigest()
            held[name] = {}
            for mode in MODES:
                packets = list(samples(seed, mode, speed, travel)) if mode != "camera" else []
                held[name][mode] = sum(s is None or s[0] != i for i, s in enumerate(packets))
                for tracker in TRACKERS:
                    key = f"{tracker}_{mode}"
                    path = root / key / "data"
                    path.mkdir(parents=True, exist_ok=True)
                    outputs = replay(tracker, mode, frames, packets)
                    continuity.setdefault(key, {})[name] = gaps(frames, outputs)
                    with (path / f"{name}.txt").open("w") as out:
                        for i, rows in enumerate(outputs, 1):
                            write_frame(out, i, rows)
            print(name, "slip" if slip else "nominal", flush=True)
    scores = evaluate(root, root, names, trackers, include_tp=True, include_frag=True)
    for key in trackers:
        for name, row in scores[key].items():
            events = continuity[key]
            counts = events[name] if name in events else sum(events.values(), Counter())
            row["gaps"] = {k: counts[k] for k in ("same", "changed", "missed")}
            row["recall"] = 100 * row["TP"] / (row["TP"] + row["FN"])
    return dict(detections_sha256=hashes, held=held, scores=scores)


def write_report(output, report):
    """Keep the pooled results in JSON and paired per-scene results in CSV."""
    output.parent.mkdir(parents=True, exist_ok=True)
    detail = output.with_suffix(".csv")
    if detail == output:
        raise ValueError("Choose a JSON report filename")
    fields = ("TP", "FP", "FN", "IDSW", "Frag", "recall", "IDF1", "HOTA", "MOTA", "AssA", "DetA")
    with detail.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("scenario", "tracker_mode", "scene", *fields, "same", "changed", "missed"))
        for group in ("nominal", "slip"):
            scores = report[group]["scores"]
            for key, rows in scores.items():
                for name, row in rows.items():
                    if name != "COMBINED_SEQ":
                        writer.writerow((group, key, name, *(row[k] for k in fields),
                                         *(row["gaps"][k] for k in ("same", "changed", "missed"))))
                scores[key] = rows["COMBINED_SEQ"]
    report["per_scene_csv_sha256"] = sha256(detail.read_bytes()).hexdigest()
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/encoder.json"))
    args = parser.parse_args()
    report = dict(dataset="Synthetic conveyor", fps=FPS, frames_per_scene=FRAMES, seeds=SEEDS,
                  speed_mm_s=SPEEDS, pixels_per_mm=PX_PER_MM, ocsort=COMMITS["ocsort"],
                  packages={k: version(k) for k in ("covryn", "trackeval", "numpy", "scipy", "lap")})
    for group in ("nominal", "slip"):
        with TemporaryDirectory() as directory:
            report[group] = run(Path(directory), group == "slip")
    write_report(args.output, report)
    print(f"Wrote {args.output} and {args.output.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
