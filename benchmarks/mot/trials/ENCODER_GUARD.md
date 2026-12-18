# Can bounded prediction help when an encoder feed stalls?

This is a follow-up on the **same eight synthetic nominal-slip scenes** in the
[conveyor trial](ENCODER.md). We saw the failures of holding a stale offset
before designing this test. We fixed one set of observer gains before running
it. These results cannot establish generalization to another line.

The [observer](encoder_guard.py) operates at 25 fps. It advances position
using the previous velocity estimate, then applies half the current position
residual, clipped before use to ±12 mm. Each accepted update changes the
forecast position by at most 6 mm. It adjusts velocity by 0.25 times the
clipped residual times the frame rate and limits this estimated velocity to
0–400 mm/s. An estimate may still move backwards on correction. A stale or
missing reading permits prediction for at most 0.5 s from last acquisition.
The estimated position goes to the coordinate transform. In a live system
the original sensor timestamp and validity must remain available separately.

Each pair compares the original held-offset strategy with the observer.
All input detection hashes were checked against the original report.

| Tracker | Feed | Recall % | FP | Switches | IDF1 | HOTA |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Covryn | encoder | 87.613 → 87.613 | 206 → 207 | 1 → 1 | 92.746 → 92.743 | 83.972 → 83.899 |
| Covryn | stale | 85.513 → 87.613 | 207 → 207 | 323 → 1 | 59.349 → 92.743 | 61.325 → 83.899 |
| Covryn | noisy | 86.415 → 87.613 | 215 → 207 | 196 → 1 | 74.272 → 92.743 | 70.619 → 83.864 |
| Covryn | loss | 87.456 → 87.613 | 209 → 207 | 22 → 1 | 90.808 → 92.743 | 82.659 → 83.833 |
| OC-SORT | encoder | 77.301 → 77.282 | 132 → 132 | 1 → 3 | 86.665 → 86.527 | 71.836 → 71.742 |
| OC-SORT | stale | 70.850 → 76.724 | 133 → 131 | 367 → 46 | 57.232 → 82.565 | 51.533 → 69.408 |
| OC-SORT | noisy | 55.209 → 77.069 | 99 → 132 | 405 → 15 | 59.401 → 85.587 | 47.944 → 71.124 |
| OC-SORT | loss | 76.110 → 77.207 | 121 → 132 | 46 → 10 | 83.108 → 86.345 | 69.438 → 71.599 |

**The observer mitigated bad packets, with a cost on healthy input.**
Covryn recovered its camera-only recall and switch count across the three
feed faults while recording one more false positive than camera-only.
OC-SORT also recovered many matches under noise, which came with 33 more
false positives. The healthy-signal OC-SORT run lost three matches and
added two switches. No real encoder, larger slip, reverse motion,
long-term outage or plant safety function was evaluated here.

Use the environment from [the conveyor trial](ENCODER.md#reproduce).

```sh
python -m unittest benchmarks.mot.trials.test_encoder_guard
python -m benchmarks.mot.trials.encoder_guard
cmp benchmark-output/encoder_guard.json benchmarks/mot/trials/results/encoder_guard.json
```

[Per-scene TrackEval results and parameters](results/encoder_guard.json)
