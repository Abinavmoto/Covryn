<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="browser/identity/covryn-lockup-night.svg">
    <img alt="Covryn" width="258" height="60" src="browser/identity/covryn-lockup-light.svg">
  </picture>
</h1>

**Covryn is an open-source tracker for fixed cameras, written in Rust with Python bindings.**

**Why did the counter go up?** Covryn links boxes from your detector, gives
each track an ID and saves the two observations behind each crossing. Replay
the same detections to find out which rule changed the count.

[**Watch Covryn vs OC-SORT**](docs/Covryn-Field-Replay.mp4) · [Replay the apple grader](docs/RECORDING.md) · [Install](#installation) · [Try your video](https://abinavmoto.github.io/Covryn/#demo) · [Watch the 30-second simulation](https://abinavmoto.github.io/Covryn/) · [Research results](docs/TRACKING_RESULTS.md) · [Docs](docs/README.md)

[![ID 4 on the apple grader at x = 212 and x = 190 on opposite sides of the same line](docs/apple-crossing.jpg)](docs/RECORDING.md)

**One crossing or zero?** The circle detector missed two nearly identical
frames. Covryn v0.2.0 kept ID 4. The observations on opposite sides were
117 ms apart, so the default 500 ms window counted one crossing. A 100 ms
window counted zero. The camera moves, so this shows how to audit an image
crossing. It cannot tell us how many apples the machine processed.

[Reproduce both counts](docs/RECORDING.md#replay-the-saved-detections) · [Film a fixed-camera test](docs/RECORDING.md#film-your-own-fixed-camera-test)

*Frames from [Apple grading and packing](https://commons.wikimedia.org/wiki/File:Apple_grading_and_packing.webm)
by Amanpanta1990. Cropped and annotated by Covryn. Image licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

**Where it fits.** Your detector supplies boxes. Covryn links them across
frames, even when the detector briefly loses sight of an object. Positions
are in pixels and IDs belong to a single camera session. This alpha has no
3D robot pose, cross-camera identification or hard real-time guarantees.
Use it to investigate counts and tracking errors. Keep safety decisions
outside the tracker. [Read the limits](docs/ROADMAP.md).

## Installation

### Python

Start in a [fresh environment](docs/INSTALLATION.md) with standard CPython
3.10 or newer. These commands install NumPy, select the matching
[v0.2.0 GitHub download](https://github.com/Abinavmoto/Covryn/releases/tag/v0.2.0)
and run a small counting example. No Rust compiler, camera or GPU needed.

```sh
python -m pip install --only-binary=:all: "numpy>=1.24"
python -m pip install --no-index --only-binary=:all: --find-links https://github.com/Abinavmoto/Covryn/releases/expanded_assets/v0.2.0 covryn==0.2.0
python -m covryn.count --demo
```

Supported downloads cover Linux x86-64 and ARM64 with glibc 2.28+,
Windows x86-64 and Apple Silicon. If pip cannot find a match, use the
direct link for your platform or [build from source](docs/INSTALLATION.md#build-from-source).

<details>
<summary>Direct downloads by platform</summary>

**Linux x86-64** (glibc 2.28+)

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.2.0/covryn-0.2.0-cp310-abi3-manylinux_2_28_x86_64.whl
python -m covryn.count --demo
```

**Linux ARM64** (glibc 2.28+)

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.2.0/covryn-0.2.0-cp310-abi3-manylinux_2_28_aarch64.whl
python -m covryn.count --demo
```

**Windows x86-64**

```powershell
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.2.0/covryn-0.2.0-cp310-abi3-win_amd64.whl
python -m covryn.count --demo
```

**macOS 11+ on Apple Silicon**

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.2.0/covryn-0.2.0-cp310-abi3-macosx_11_0_arm64.whl
python -m covryn.count --demo
```

Linux ARM64 CI uses a hosted runner. Jetson performance remains unmeasured.
See [source builds](docs/INSTALLATION.md#build-from-source) for other platforms.

</details>

The demo tracks one synthetic cup across the centre line and back. It writes
two JSON events to stdout and a summary to stderr. Here are selected fields
from the first event.

```json
{"track_id": 1, "direction": "left_to_right", "inferred_interval_s": [0.2, 0.5]}
```

On frame 2 the cup centre was at x = 196 px. On frame 5 it was at x = 220 px.
Those observations bracket the line at x = 208 px. Each event includes both
frame numbers, detection row indices, the counting rule and a reproducible
event ID. The exact crossing time is unknown.

### Rust

Add this dependency to `Cargo.toml` with Rust 1.87+.

```toml
[dependencies]
covryn = { git = "https://github.com/Abinavmoto/Covryn.git", tag = "v0.2.0", features = ["tracking"] }
```

The [native tracker](examples/multi_object_tracking.rs) runs without Python.
The `tracking` feature adds no dependencies. The crate uses `std` and heap
allocation. Omit the feature for [estimation only](docs/API.md#native-rust).

## Replay a real crossing

From the repository root, use the [saved detections](examples/connectors/apple.jsonl)
to reproduce the apple example. Only the event window changes.

```sh
covryn-count examples/connectors/apple.jsonl
covryn-count examples/connectors/apple.jsonl --max-event-gap-s 0.1
```

The first run reports one right-to-left crossing for ID 4. The second reports
zero. [Inspect frames 23 and 30](docs/RECORDING.md#read-the-evidence) or
[record a bottle, packing station or dispatch door](docs/RECORDING.md#film-your-own-fixed-camera-test).

## Track your detector's boxes

Use one tracker per camera session. Pass increasing source timestamps in
seconds and boxes in `[left, top, right, bottom]` order. Send an empty list
when a frame contains no detections.

```python
from covryn import MultiObjectTracker

tracker = MultiObjectTracker(min_hits=2)
frames = [
    (0.0, [[10, 20, 30, 60]]),
    (0.1, [[11, 20, 31, 60]]),
    (0.2, []),
    (0.3, [[13, 20, 33, 60]]),
]

for time_s, boxes in frames:
    tracks = tracker.update(time_s, boxes)
    links = [(a.detection_index, a.track_id) for a in tracker.associations()]
    print(time_s, [(t.id, t.confirmed, t.observed) for t in tracks], links)
```

Each line shows time, tracks `(id, confirmed, observed)` and assignments
`(detection row, track ID)`.

```text
0.0 [(1, False, True)] [(0, 1)]
0.1 [(1, True, True)] [(0, 1)]
0.2 [(1, True, False)] []
0.3 [(1, True, True)] [(0, 1)]
```

At 0.2 s the tracker predicts a position for ID 1. The empty assignment
list tells the counter there is no observation to count. At 0.3 s detection
row 0 matches ID 1 again. The [tracking guide](docs/MULTI_OBJECT_TRACKING.md)
covers class labels, confidence thresholds, recovery windows and capacity limits.

### New in v0.2.0

For a regular stream, set the rate of **processed** frames. A camera may
record at 30 fps while your detector produces 10 updates per second.
In that case try the following on your export.

```sh
covryn-replay detections.jsonl --video-fps 10 > video-tracks.jsonl
covryn-count detections.jsonl --video-fps 10 > video-events.jsonl
```

[Video profiles](docs/MULTI_OBJECT_TRACKING.md#video-profile) add overlap
matching, optional shared motion for scored detections, and dense matching
for preselected boxes. The default tracker and event rules are unchanged.

## Replay a disputed count

Export video detections from the [browser demo](https://abinavmoto.github.io/Covryn/#demo)
or the [Python connector](examples/connectors/README.md). Save the export as
`detections.jsonl`. Both commands read the original detections.

```sh
covryn-replay detections.jsonl > tracks.jsonl
covryn-count detections.jsonl > events.jsonl
```

The [default rule](examples/connectors/COUNTING.md) requires two confirmed
observations on opposite sides of the centre band within 0.5 seconds.
It counts each ID once per direction per session. A returning part can count
in reverse. Repeated trips in the same direction need a different rule.

**Equal totals can hide different events.** On 120 frames of OpenCV's
`vtest.avi`, motion alone and motion with colour each produced four crossings.
Only two matched on direction and both supporting detections. The clip lacks
independent crossing labels, so accuracy remains unknown.
[Inspect the event differences](benchmarks/detection/appearance.md) · [Try the colour experiment](https://abinavmoto.github.io/Covryn/crossing.html)

### What happens behind a guard?

[Step through the simulated conveyor](https://abinavmoto.github.io/Covryn/replay.html)
and compare Covryn with a tracker that only checks the previous frame.

[![Synthetic conveyor replay comparing Covryn and a previous-frame overlap tracker when a carton disappears](browser/replay/conveyor.gif)](https://abinavmoto.github.io/Covryn/replay.html)

**What happens in the simulation?** At 10 frames per second, Covryn kept
the same ID through gaps of 3 and 8 frames. After 16 misses it gave the
carton a new ID. When two cartons crossed, it swapped their IDs even with
every box visible. [See the test inputs](benchmarks/detection/occlusion.md).

## How well does it track?

[**Watch the 24-second field comparison**](docs/Covryn-Field-Replay.mp4) · [Frame ranges and credit](docs/RECORDING.md#watch-two-truck-tracking-decisions) · [Reproduce the new test](benchmarks/mot/holdout)

The first clip shows Covryn reporting the same truck ID after an 18-frame
gap. The second shows the cost of accepting weak detections. A box over
an excavator keeps coming back as a truck. Both trackers received the
same detector output. These two excerpts come from the earlier study.

### New test on 9,000 construction frames

| Tracker | False boxes ↓ | Recall ↑ | ID switches ↓ |
| --- | ---: | ---: | ---: |
| OC-SORT | 3,782 | 5.99% | 19 |
| ByteTrack | 6,437 | 13.44% | 14 |
| Covryn v0.2.0 with shared motion | 7,089 | 19.54% | 23 |
| Experimental score recovery and history | 7,267 | 19.62% | 25 |

Each unmatched box counts once per frame. These three previously unused
clips contain one labelled truck each. The higher recall came with more
false boxes and ID switches. The [BoostTrack++ and Frigate adaptations](benchmarks/mot/holdout/protocol.md)
stay in research. The 67% recall observed on four DanceTrack development
videos did not transfer. All methods passed the zero-lookahead replay checks.

On [seven MOT17 training videos](benchmarks/mot/IDENTITY.md), shared motion
reduced ID switches from the [v0.1.0 baseline](benchmarks/mot/README.md)
of 925 to 442. OC-SORT had 463 and fewer false positives. We tuned on those
videos. [Other experiments](docs/TRACKING_RESULTS.md) cover people, sports
and dance. None of these tracking scores measures production counts.

## More ways to use Covryn

| Task | Start here |
| --- | --- |
| Tune tracking through missed detections | [Two-stage example](examples/two_stage_tracking.py) · [Association policies](examples/association_policy.py) |
| Measure tracker latency on your CPU | [Rust benchmark](examples/tracking_benchmark.rs) · [Measurements and limitations](BENCHMARKS.md) |
| Filter sensor readings and check freshness | [Scalar sensors](docs/SENSOR_STREAMS.md) · [Pressure example](examples/iiot_sensor_stream.py) · [SKAB evaluation](docs/IIOT_SKAB.md) |
| Estimate or smooth a trajectory | [Streaming Kalman filter](docs/STREAMING.md) · [Batch filtering and RTS smoothing](docs/API.md) · [Python example](examples/tracking_demo.py) |

The estimation API supports linear models. See [compatibility](docs/COMPATIBILITY.md)
for the supported FilterPy subset and [migration](docs/NAMING.md) for older
`filterpy_rust` imports.

## Optional experimental replay refinement

`covryn-replay --refine` is off by default. Without the flag, replay
output is unchanged. With the flag, recorded shared-motion or dense
tracks keep their original boxes, links and IDs, and gain a separate
`refined_bbox`. The correction uses up to four future frames, about
160 ms at 25 fps, so it is for offline or recorded video only.

On the archived training runs, MOT17 Faster R-CNN false positives fell
from 1,718 to 1,656 and measured switches from 442 to 429. MOT20 false
positives fell from 4,542 to 4,259 and switches from 3,658 to 3,557.
MOT17-04-SDP lost 7 matches and gained 4 false positives. Switch changes
come from evaluation matching, not better association. See the
[localization report](benchmarks/mot/LOCALIZATION.md).

## Contribute

Found a missed count or an ID switch? [Open an issue](https://github.com/Abinavmoto/Covryn/issues/new)
with a minimal detection trace, the first affected frame, expected and actual
IDs, version and settings. Remove confidential data before sharing.

[Whitepaper](https://abinavmoto.github.io/Covryn/whitepaper.html) · [Contributor setup](CONTRIBUTING.md) · [Tracking tasks](docs/CONTRIBUTOR_TRACKING_TASKS.md) · [Verification](verification/README.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
