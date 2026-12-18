# Does belt displacement help a tracker keep the same carton ID?

This is a **synthetic** test of an extra sensor. It measures the change
within each tracker when the same camera detections are expressed in belt
coordinates. Neither method receives the true carton positions, the slip
state, future measurements or gap labels. The signal is deliberately
informative. Camera-only leaderboard claims cannot follow from this test.

**Keep the adapter experimental.** Covryn already estimates shared motion.
The encoder left its nominal recall, false positives, switches, IDF1 and
immediate gap results unchanged in all eight scenes. HOTA rose by 0.206
points. Assuming constant speed recovered nearly the same HOTA. Under
larger slip the two extra Covryn matches and two fewer false positives
also appeared with constant speed. This experiment provides little
evidence for adding an encoder to this Covryn profile.

OC-SORT benefited more. The encoder reduced switches in every paired
scene, from 70 to 1 overall under nominal slip and from 94 to 20 under
larger slip. OC-SORT emitted fewer false positives and matched fewer
carton boxes than Covryn with either input.

| Slip | Tracker | Input | Recall | FP | Switches | IDF1 | HOTA | Same ID by third frame |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nominal | Covryn | Camera | 87.613% | 206 | 1 | 92.746 | 83.766 | 187/189 |
| Nominal | Covryn | Encoder | 87.613% | 206 | 1 | 92.746 | 83.972 | 187/189 |
| Nominal | OC-SORT | Camera | 76.843% | 134 | 70 | 77.441 | 66.750 | 122/189 |
| Nominal | OC-SORT | Encoder | 77.301% | 132 | 1 | 86.665 | 71.836 | 153/189 |
| Larger | Covryn | Camera | 87.849% | 214 | 15 | 90.578 | 79.943 | 176/186 |
| Larger | Covryn | Encoder | 87.861% | 212 | 15 | 90.591 | 80.005 | 176/186 |
| Larger | OC-SORT | Camera | 77.179% | 135 | 94 | 76.842 | 66.405 | 115/186 |
| Larger | OC-SORT | Encoder | 77.732% | 131 | 20 | 84.469 | 71.024 | 143/186 |

**Why allow three frames?** Covryn immediately reported the same ID for
187/189 nominal gaps and 176/186 larger-slip gaps, with either input.
Standard OC-SORT requires a three-hit streak after a gap. No immediate
return pair matched at both endpoints in these four OC-SORT runs.
That can reflect delayed reporting even when the internal ID survives.
We added the [three-frame check](encoder_grace.py) after seeing this issue.
It keeps the original pre-gap endpoint, then takes the **first** match on
the reappearance frame or either of the next two frames. This adds up to
80 ms of reporting tolerance during evaluation. Neither tracker receives
future detections. [Return counts](results/encoder_grace.csv) distinguish
changed IDs from missing reports.

**Sensor failure matters.** On nominal clips, noisy readings increased
Covryn switches from 1 to 196. Stale bursts raised them to 323, and
packet loss to 22. With the sensor completely offline both trackers
reproduced their camera-only scores. Test clock synchronization and
an explicit handover to camera-only motion before considering real
equipment. Freezing a stale offset and then jumping to the next reading
caused large errors in this stress test. A [separate follow-up](ENCODER_GUARD.md)
tested bounded prediction during outages.

## What the adapter sees

The [adapter and generator](encoder.py) assume a fixed camera looking
straight down at a planar belt moving horizontally. Each camera frame may
have an encoder packet containing the acquisition frame and an unwrapped
cumulative position in millimetres. Subtract the travel since the first
accepted packet from both horizontal coordinates at 2 pixels/mm. Apply
the inverse translation to the tracker output. No detections are removed
and no predicted rows are added. A constant origin of 8,192 pixels keeps
coordinates positive for OC-SORT's negative sentinel in these short clips.
A continuous deployment needs a bounded coordinate reset strategy.

Covryn uses its shared-motion video profile. OC-SORT uses the repository's
pinned standard implementation with the optional BYTE pass disabled.
Both trackers keep their own association, confirmation and output rules.
We reset them on each replay. No settings vary by scene.

## Paired experiment

Each condition has eight 160-frame, 25 fps clips. Four fixed seeds
(3, 19, 41, 71) are crossed with belt speeds of 120 and 300 mm/s.
The 1,280 × 480 field shows two lanes of 80 × 64 pixel cartons with jittered
spacing. The belt stops and restarts twice, with three-frame ramps. An
80-pixel guard hides detections when the carton centre passes behind it.
Other detections have independent 4% dropouts and 2-pixel standard deviation
noise on each side. A random false box can appear with 12% probability per
frame. A stationary background lookalike recurs for seven frames every 40.
All reported detections exceed 0.5 confidence. Hidden cartons remain in
ground truth.

The belt and the cartons can disagree. Each carton starts slipping at a
separately drawn position. It loses 40–100% of the belt's incremental motion
until its lag reaches an individual cap. Nominal caps are 1–2 mm and the
stress condition uses 20–40 mm. The encoder sees the belt alone. Seeds
are reused across conditions, so these paired scenes are correlated.

The nominal encoder has 0.25 mm Gaussian noise and 0.5 mm quantization.
The constant-speed placebo integrates the stated speed through stops.
The bias test inflates displacement by 25%. The noise test increases the
standard deviation to 8 mm. Stale packets are five frames old for 12 out
of every 40 frames. Packet loss is independently sampled at 15%. The
offline control supplies no packets. Stale or missing packets freeze the
last accepted offset. A later update can cause a jump.

TrackEval scores all in-frame labels in MOTChallenge format with one
target class. Recall is TP / (TP + FN) at the CLEAR 0.5 IoU threshold.
The gap diagnostic considers every pair of successive detections of the
same labelled carton separated by 2–12 missing frames. At each endpoint
it selects the reported box with highest IoU of at least 0.5. An absent
match at either end counts as missed. It scores the other gaps by whether
the two IDs agree. This separate measure does not impose CLEAR's preference
for the previous match. There are 189 qualifying gaps with nominal slip
and 186 under stress. The gap diagnostic excludes 12 and 14 longer gaps
respectively. TrackEval still scores every frame.

## Reproduce

Use the [pinned Python environment](../VIDEO.md#reproduce-from-the-source-tree)
and verified baseline cache. No video or external labels are required.

```sh
python -m unittest benchmarks.mot.trials.test_encoder
python -m benchmarks.mot.trials.encoder
python -m benchmarks.mot.trials.encoder_grace
cmp benchmark-output/encoder.json benchmarks/mot/trials/results/encoder.json
cmp benchmark-output/encoder.csv benchmarks/mot/trials/results/encoder.csv
cmp benchmark-output/encoder_grace.csv benchmarks/mot/trials/results/encoder_grace.csv
```

The [pooled JSON](results/encoder.json) includes sensor hold counts, detector
stream hashes and the SHA-256 of the [per-scene CSV](results/encoder.csv).
Use the same package versions and platform for byte comparisons.
