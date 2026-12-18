# Count objects crossing a line

From any directory, with [Covryn installed](../../README.md#installation),
try one synthetic cup moving right, pausing, then returning. This example
needs no model, camera, OpenCV or network.

```sh
python -m covryn.count --demo
```

The fixture has 13 frames at 10 fps. Both events use track 1. The expected
left-to-right interval is frames 2–5 (0.2–0.5 s) and the right-to-left interval
is frames 8–11 (0.8–1.1 s). The command writes one event per line to stdout
and a JSON summary to stderr.

## Comparing the video profile

With a [source build](../../docs/INSTALLATION.md#build-from-source), replay
a saved trace at its expected processed frame rate. For a 10 Hz stream run

```sh
covryn-replay detections.jsonl --video-fps 10 > video-tracks.jsonl
covryn-count detections.jsonl --video-fps 10 > video-events.jsonl
```

Four optional flags work with `--video-fps` in both commands.

- `--unscored` gives all supplied boxes equal weight. A zero can start a
  track. Use it only if every row is a candidate. The input schema still
  requires a confidence value and the original value remains visible.
- `--observation-recovery` checks the last observed location of a lost
  part if the motion prediction misses. A replacement at the same location
  may reuse an ID, so check missed and duplicate crossings on your own line.
- `--dense` uses smoother motion estimates and matches active and lost IDs
  together. It requires `--unscored` and excludes `--observation-recovery`.
  A retained ID can compete with an active ID for the same detection.
- `--shared-motion` estimates a common frame displacement from the median
  of provisional matches. Use this option alone with `--video-fps` and
  scored detections. A group of parts moving together on a belt can bias
  the estimate even when the camera is stationary.

For a crowded recording where every supplied box is a candidate, try

```sh
covryn-replay detections.jsonl --video-fps 10 --unscored --dense > dense-tracks.jsonl
covryn-count detections.jsonl --video-fps 10 --unscored --dense > dense-events.jsonl
```

Each replay frame and count rule records enabled options as `true` under
`unscored`, `observation_recovery`, `dense` or `shared_motion`. Omitted
flags leave earlier records and event IDs unchanged. See the
[score and recovery tests](../../benchmarks/mot/ROBUSTNESS.md) and
[identity comparisons](../../benchmarks/mot/IDENTITY.md).

Both commands still use the original observation timestamps. The option
changes the tracking settings and may change IDs. The replay and event
rule record `tracker_profile` and `video_fps`. Those fields affect event
hashes, so compare crossings by direction and the two supporting detections
when assessing a change. Keep evaluation runs separate from production
counts. Omit the flag for the original browser-compatible settings.
The [video profile](../../docs/MULTI_OBJECT_TRACKING.md#video-profile-source-builds)
requires overlapping predictions and consecutive observations to start a
confirmed track. Independently label the crossings to measure accuracy.

## Replay a recording

Use a single [connector](README.md) or browser detection export. For the
included COCO class map, cup is 41. Omit the class filter to count all classes.

```sh
python -m covryn.count detections.jsonl --class-id 41 > events.jsonl
```

Use the original detection rows. [Session](../../python/covryn/replay.py) checks the stream,
session, frame dimensions, contiguous frame IDs starting at zero and increasing
source times. It runs the tracker again, ignoring any saved associations.
A failed command can leave partial output. Discard it and check the input.
Start a fresh counter for each stream or reset.

## What triggers an event

- The vertical line runs from the top to the bottom of the image at
  `--line-x 0.5`, measured as a fraction of the original image width.
  The centre of the **observed detection box** must move from one side of
  the line to the other. The default `--band 0.01` ignores centres within
  1% of the image width on either side, including the edges.
- Both endpoints need a confirmed, observed track with the same local ID.
  The optional class filter applies to the associated detection after tracking.
  Predictions and tentative births cannot supply evidence.
- At most `--max-event-gap-s 0.5` seconds may separate the last qualifying
  point on the old side and the first on the new side. A longer pause inside
  the band or a longer absence clears the earlier evidence. A short gap can
  produce an inferred interval. The exact crossing instant remains unknown.
- Each ID counts once per direction per session. A return can count in the
  opposite direction. Later trips in an already counted direction are suppressed.
  This rule suits a single pass or round trip. Repeated cycles need a different
  rule. A broken track or duplicate box can still distort the count.

Each `covryn.directional-crossing.v1` record includes the rule, stream, session,
track, direction, image size, `inferred_interval_s` and the two supporting
observations. Each endpoint includes the frame, source time, exact detection
row index, class, association stage and centre in source pixels. The SHA-256
event ID is deterministic for the same evidence and configuration. Keep the
input file, its manifest and the source revision to reproduce the run.

## Reproduce the public video example

From the repository root, use the [detector benchmark protocol](../../benchmarks/detection/README.md)
and fresh output directories. The following POSIX shell commands use
OpenCV's [vtest.avi](https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi),
frames 0–119 at 10 fps. The expected file SHA-256 is
`45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf`.

```sh
set -e
python -m pip install -r examples/connectors/requirements.txt
mkdir -p data
curl -fL https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi -o data/vtest.avi
for detector in yolox nanodet
do
  run="benchmark-output/count-$detector"
  python -m examples.connectors.detect --download-model --detector "$detector" \
    --video data/vtest.avi --max-frames 120 --output-dir "$run" \
    --source-note "OpenCV vtest.avi, first 120 frames, local comparison"
  python -m covryn.count "$run/detections.jsonl" --class-id 0 > "$run/events.jsonl"
done
```

With ONNX Runtime 1.23.2, OpenCV 4.12.0 and the default counting rule,
the person class (0) produced these **candidate events**.

| Detector | Left to right | Right to left |
| --- | ---: | ---: |
| YOLOX-Nano | 2 | 2 |
| NanoDet | 2 | 3 |

For example, NanoDet track 3 moved from x ≈ 392 to 374 to 394 px in frames
100–102, crossing the 384 px line twice in 0.2 s. Inspect the video before
interpreting a rapid reversal. This example has no independent reference
labels. These counts establish neither the number of distinct people nor
which result is more accurate. For an evaluation, label each crossing and
direction independently, match events one-to-one with a declared time tolerance,
and report misses, duplicates and other false events separately.
