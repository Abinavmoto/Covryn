"""Post-hoc return check. Allow two extra reporting frames for both trackers."""

from collections import Counter
import csv
from pathlib import Path

from .encoder import SEEDS, SPEEDS, TRACKERS, gaps, replay, samples, scene


def main():
    path = Path("benchmark-output/encoder_grace.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(("scenario", "tracker", "mode", "grace_frames", "same", "changed", "missed"))
        for group in ("nominal", "slip"):
            for name in TRACKERS:
                for mode in ("camera", "encoder"):
                    totals = {0: Counter(), 2: Counter()}
                    for speed in SPEEDS:
                        for seed in SEEDS:
                            frames, travel = scene(seed, speed, group == "slip")
                            packets = list(samples(seed, mode, speed, travel)) if mode == "encoder" else []
                            output = replay(name, mode, frames, packets)
                            for grace, counts in totals.items():
                                counts.update(gaps(frames, output, grace))
                    for grace, counts in totals.items():
                        writer.writerow((group, name, mode, grace, counts["same"], counts["changed"], counts["missed"]))
                    print(group, name, mode, totals, flush=True)


if __name__ == "__main__":
    main()
