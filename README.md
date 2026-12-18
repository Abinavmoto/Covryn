<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="browser/identity/covryn-lockup-night.svg">
    <img alt="Covryn" width="258" height="60" src="browser/identity/covryn-lockup-light.svg">
  </picture>
</h1>

**Auditable 2D object tracking for fixed cameras, in Rust and Python.**

Feed Covryn timestamped boxes from your detector. It assigns local track IDs
and records which detection went to which track. If a conveyor count looks
wrong, you can replay the detections and inspect the two observations behind
each crossing.

[**Watch the 30-second conveyor replay**](https://abinavmoto.github.io/Covryn/replay.html) · [Install](#installation) · [Try your video](https://abinavmoto.github.io/Covryn/#demo) · [Documentation](docs/README.md) · [Whitepaper](https://abinavmoto.github.io/Covryn/whitepaper.html)

[![Synthetic conveyor replay comparing Covryn and a previous-frame overlap tracker when a carton disappears](browser/replay/conveyor.gif)](https://abinavmoto.github.io/Covryn/replay.html)

**Will the carton keep its ID behind a guard?** In this synthetic replay at
10 fps, Covryn kept the ID after 3 and 8 missed detections. After 16 misses
it assigned a new ID. When two cartons crossed, both trackers swapped IDs
even though the detector found every box. [Inspect the inputs and results](benchmarks/detection/occlusion.md).

**Scope** · Alpha software. Positions are in image pixels. IDs belong to one
camera session and can switch. Covryn provides no camera-motion compensation,
3D robot pose, cross-camera identification or hard real-time guarantees.
Sensor filters use linear models. EKF and UKF fusion are outside the
[current scope](docs/ROADMAP.md).

## Installation

### Python

Use a [fresh environment](docs/INSTALLATION.md) with standard CPython 3.10+.
The [v0.1.0 release](https://github.com/Abinavmoto/Covryn/releases/tag/v0.1.0)
includes the tracker, replay and counting commands. Pip installs NumPy.
The demo runs without Rust, a camera, a model or a GPU.

**Linux x86-64** (glibc 2.28+)

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.1.0/covryn-0.1.0-cp310-abi3-manylinux_2_28_x86_64.whl
python -m covryn.count --demo
```

<details>
<summary>Linux ARM64, Windows x86-64 and Apple Silicon</summary>

**Linux ARM64** (glibc 2.28+)

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.1.0/covryn-0.1.0-cp310-abi3-manylinux_2_28_aarch64.whl
python -m covryn.count --demo
```

**Windows x86-64**

```powershell
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.1.0/covryn-0.1.0-cp310-abi3-win_amd64.whl
python -m covryn.count --demo
```

**macOS 11+ on Apple Silicon**

```sh
python -m pip install https://github.com/Abinavmoto/Covryn/releases/download/v0.1.0/covryn-0.1.0-cp310-abi3-macosx_11_0_arm64.whl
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
covryn = { git = "https://github.com/Abinavmoto/Covryn.git", tag = "v0.1.0", features = ["tracking"] }
```

The [native tracker](examples/multi_object_tracking.rs) runs without Python.
The `tracking` feature adds no dependencies. The crate uses `std` and heap
allocation. Omit the feature for [estimation only](docs/API.md#native-rust).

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

## How does it compare on real detections?

We replayed identical detections through Covryn, ByteTrack and OC-SORT.
Two opt-in Covryn profiles reduced total ID switches while matching more
boxes on each of 11 training videos. **These are development results.**
We used all seven MOT17 videos and three of the four MOT20 videos for tuning.

| Input | Tracker | ID switches ↓ | Recall ↑ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: |
| MOT17 scored | Covryn video | 581 | 51.39% | 56.35 | 48.20 |
| | Covryn shared motion | 442 | 51.69% | 58.24 | 49.72 |
| | ByteTrack | 625 | 51.43% | 55.28 | 47.42 |
| | OC-SORT | 463 | 49.25% | 54.40 | 46.97 |
| MOT20 equal weight | Covryn unscored | 8,835 | 52.64% | 42.42 | 37.66 |
| | Covryn dense | 3,658 | 52.82% | 53.72 | 44.28 |
| | ByteTrack | 5,995 | 52.44% | 47.60 | 40.56 |
| | OC-SORT | 4,541 | 47.11% | 47.96 | 40.61 |

OC-SORT produced fewer false positives on both datasets and fewer switches
on five videos. See the [per-video results and reproduction steps](benchmarks/mot/IDENTITY.md).
These pedestrian benchmarks cannot establish conveyor counting accuracy.

For recorded detections, an [experimental replay option](benchmarks/mot/LOCALIZATION.md)
uses up to four future frames to refine box coordinates. False positives fell
on both primary benchmarks. One alternate detector stream lost seven matches.
The table above uses the original online boxes.

For scored boxes with common image motion, try `shared_motion=True`.
For crowded scenes with preselected boxes, try `unscored=True, dense=True`.
The latter accepts even zero-score rows. [Check what the scores mean](benchmarks/mot/ROBUSTNESS.md)
before using it.

With a [source build](docs/INSTALLATION.md#build-from-source), try
[`MultiObjectTracker.for_video(width=1920, height=1080, fps=30)`](docs/MULTI_OBJECT_TRACKING.md#video-profile-source-builds)
or pass `--video-fps 10` to replay or count for a 10 fps detection stream.
Use the rate at which you process frames. The v0.1.0 wheels and browser
demo use the original profile.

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

## Contribute

Found a missed count or an ID switch? [Open an issue](https://github.com/Abinavmoto/Covryn/issues/new)
with a minimal detection trace, the first affected frame, expected and actual
IDs, version and settings. Remove confidential data before sharing.

[Contributor setup](CONTRIBUTING.md) · [Tracking tasks](docs/CONTRIBUTOR_TRACKING_TASKS.md) · [Verification](verification/README.md) · [Changelog](CHANGELOG.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
