# Multi-object tracking

`MultiObjectTracker` accepts unordered axis-aligned detections and maintains local track IDs across timestamped frames. It combines a linear motion model, innovation gating, global assignment and an explicit track lifecycle. Inputs can come from any detector that provides boxes in a consistent coordinate system.

The tracking component requires no neural runtime, model weights, video decoder, OpenCV or assignment-library dependency. Python uses the package's existing NumPy dependency. Native Rust users enable the optional `tracking` Cargo feature; it is disabled by default for the core crate. Standard Python wheels include it.

## Native Rust usage

Enable `features = ["tracking"]` on the `filterpy-rust-core` dependency. The public types are in `filterpy_rust_core::tracking`: `MultiObjectTracker`, `TrackerConfig`, `Detection`, `BoundingBox` and `TrackedObject`.

The [native example](../examples/multi_object_tracking.rs) shows unordered detections, confirmation and a short occlusion:

```bash
cargo run --locked --release --features tracking --example multi_object_tracking
```

`MultiObjectTracker::update(timestamp_s, &detections)` returns a `Result<Vec<TrackedObject>, TrackingError>`. Handle capacity and numerical errors explicitly; a failed frame leaves the preceding tracker state intact.

## Python usage

```python
from filterpy_rust import MultiObjectTracker

tracker = MultiObjectTracker(max_age_s=1.0, min_hits=2)

tracker.update(
    0.0,
    [[10.0, 20.0, 30.0, 50.0], [100.0, 20.0, 120.0, 50.0]],
    scores=[0.92, 0.87],
    class_ids=[0, 0],
)

# Detection order may change from frame to frame.
tracks = tracker.update(
    0.1,
    [[101.0, 20.0, 121.0, 50.0], [11.0, 20.0, 31.0, 50.0]],
    scores=[0.88, 0.93],
    class_ids=[0, 0],
)
for track in tracks:
    print(track.id, track.bbox, track.confirmed, track.observed)

# Keep empty frames: prediction and time-based expiry still apply.
predictions = tracker.update(0.2, [])
```

Boxes use `[left, top, right, bottom]`, with finite coordinates and positive width/height. Scores are finite numbers in `[0, 1]`; omitted scores default to `1.0`. Class IDs are unsigned 32-bit integers or `None`; omitted IDs are unknown. A one-dimensional box must be wrapped as a one-row list or array.

Timestamps are finite, nonnegative seconds and must strictly increase per instance. Use the source timestamp for the frame rather than the wall-clock time at which a queued frame is processed. A new frame containing no detections is `update(timestamp, [])`; it is not a missing call.

Invalid input, invalid timestamps and capacity overflow fail without committing any part of that frame. A subsequent valid update can reuse the failed frame's timestamp. `reset()` clears the tracks and time and restarts local IDs. Namespace IDs by stream and reset epoch when combining outputs from independent streams.

## Returned tracks

Each call returns all active `TrackedObject` snapshots, ordered by ID. Snapshot fields are:

| Field | Meaning |
| --- | --- |
| `id` | Local association ID, not a verified physical identity |
| `bbox` | Estimated `(left, top, right, bottom)` box |
| `class_id` | Known class label or `None` |
| `confidence` | Score from the latest associated detection; retained on predictions |
| `last_seen_s` | Timestamp of the latest associated detection |
| `age_s` | Time since the track was created |
| `hits` | Total associated detections, including creation |
| `confirmed` | `hits >= min_hits`; observations need not be consecutive |
| `observed` | The current frame matched a detection to the track or created it |
| `velocity_x`, `velocity_y` | Estimated center velocity in coordinate units per second |

Time since the last observation is `current_timestamp - last_seen_s`, which is different from `age_s`.

Tentative and unobserved tracks are included so applications can choose their own display and event policy. For an event that requires a current confirmed observation, explicitly require `track.confirmed and track.observed`. A predicted track is an estimate through a gap, not a new detection.

## Association and lifecycle

The state is `[center_x, velocity_x, center_y, velocity_y, width, height]`. Center motion uses constant velocity with continuous white-acceleration noise. Width and height use random-walk noise. Both transition and process covariance depend on elapsed time.

For each frame:

1. Expire tracks whose time since the last observation is **greater than** `max_age_s`, before matching new detections.
2. Predict each remaining track to the new timestamp.
3. Score candidate observations `[center_x, center_y, width, height]` using normalized innovation squared (squared Mahalanobis distance).
4. Exclude pairs above the configured gate. Pairs with two known, different class labels are also excluded; an unknown label does not block a match.
5. Use global Hungarian assignment to maximize the number of valid matches, then minimize their total innovation score.
6. Correct matched tracks, retain unmatched predictions, and create tracks for unmatched detections. A new track is immediately confirmed when `min_hits=1`; otherwise it begins as tentative.

The gate excludes an association; it does not discard an unmatched detection. False positives can therefore create new tracks. Apply a detector-score policy upstream if the application requires one. Scores are metadata and are never converted automatically to measurement covariance.

A return after expiry creates a new local ID. Confirmation is based on total observations, not consecutive hits. These semantics differ from some SORT-family implementations; this component does not claim to reproduce a particular tracker.

### Configuration

```python
tracker = MultiObjectTracker(
    max_tracks=256,
    max_detections=256,
    max_age_s=1.0,
    min_hits=2,
    max_mahalanobis_squared=16.0,
    acceleration_spectral_density=25.0,
    size_spectral_density=4.0,
    measurement_variance=4.0,
    initial_velocity_variance=100.0,
)
```

| Parameter | Interpretation |
| --- | --- |
| `max_tracks`, `max_detections` | Positive capacity limits, each at most 1,024 |
| `max_age_s` | Maximum permitted time since an observation; zero prevents persistence across positive time gaps |
| `min_hits` | Positive total-observation count required for confirmation |
| `max_mahalanobis_squared` | Finite nonnegative gate on the four-dimensional innovation score |
| `acceleration_spectral_density` | Center process-noise intensity, coordinate units squared per second cubed |
| `size_spectral_density` | Width/height process-noise intensity, coordinate units squared per second |
| `measurement_variance` | Positive shared diagonal variance for center, width and height observations |
| `initial_velocity_variance` | Initial center-velocity variance, coordinate units squared per second squared |

The remaining noise intensities, gate and age values must be finite and nonnegative. Defaults illustrate pixel coordinates; calibrate them for detector errors, motion and sampling. The four-dimensional gate is not the same threshold as the two-dimensional center example in [Motion estimation](TRACKING.md).

Configured capacities bound state and assignment work. Storage is heap allocated and grows with active tracks. With `T` active tracks and `D` detections, the dense assignment cost matrix contains `T * (D + T)` numbers. The rectangular solver has worst-case time proportional to `T² * (D + T)`; separated scenes can be substantially easier than crowded scenes. Set limits for the expected scene and measure on the intended hardware; this component makes no allocation-free or hard real-time claim. Each camera or independent coordinate stream uses its own instance, leaving sharding and scheduling to the application.

## Replay JSONL detections

The [reference example](../examples/multi_object_tracking.py) runs without a detector:

```bash
python examples/multi_object_tracking.py
python examples/multi_object_tracking.py --output-dir output/multi_object_tracking
python examples/multi_object_tracking.py \
  --input-jsonl detections.jsonl \
  --max-tracks 64 \
  --max-detections 64 \
  --output-dir output/multi_object_tracking
```

Input is one JSON object per frame:

```jsonl
{"timestamp_s":0.0,"detections":[{"bbox":[10,20,30,50],"confidence":0.92,"class_id":0},{"bbox":[100,20,120,50],"confidence":0.87,"class_id":0}]}
{"timestamp_s":0.1,"detections":[]}
{"timestamp_s":0.2,"detections":[{"bbox":[102,20,122,50],"confidence":0.89,"class_id":0},{"bbox":[12,20,32,50],"confidence":0.94,"class_id":0}]}
```

`timestamp_s`, `detections` and each detection's `bbox` are required. `confidence` and `class_id` use the defaults described above. An optional nonempty string `reference_id` identifies a labeled object for the example's evaluation only. It is never passed to `MultiObjectTracker`.

The example reads JSONL incrementally and streams CSV output. Unlabeled input does not require retaining prior frames or prior output snapshots. Optional reference diagnostics retain a summary per reference label and its emitted IDs. Without `--output-dir`, the command prints a JSON summary without writing files.

With an output directory:

- `tracking.csv` records each active track, its flags and observation age. A frame with no active tracks has a row with a blank `track_id`, preserving empty frames.
- `summary.json` records configuration, input/output counts, births, expirations, final active tracks and optional reference diagnostics.

An invalid input stops replay. A CSV written before the error can contain the valid prefix; treat the command's exit status as authoritative. Original detection data is unchanged.

### Synthetic scene and diagnostics

The default seeded scene has 40 frames with shuffled detections, two separated moving objects, a short occlusion, an absence beyond the default expiry interval, a fully empty frame and an overlapping detection of a different known class.

With default settings, the short gap should preserve an object's ID, while return after the long gap should create a new ID. The different-class detection should create a separate track. The example reports these through per-reference emitted-ID lists, ID-change counts and lifecycle counts; it does not report detector mAP, HOTA, IDF1 or real camera throughput.

Reference comparison happens after tracker output. It scores only a unique observed output with compatible class and box IoU of at least `0.5`; ambiguous or unmatched comparisons are counted separately. Duplicate reference IDs within a frame are also left unscored. This diagnostic matching does not influence tracking. An ID change after intentional expiry is included in the count and is expected behavior, not automatically an association error.

## Limits and evaluation

This motion-based component has no appearance embedding, re-identification model or camera-motion compensation. Nearby objects with similar motion or size, crossings, changing class predictions and prolonged occlusion can change IDs. Output stability in a separated synthetic scene does not establish identity preservation in a difficult real scene.

Keep coordinate transforms consistent when crops or resolutions change. Use separate evaluation data to tune noise and lifecycle parameters. Compare tracking quality as well as runtime, and include prediction, gating, assignment and lifecycle processing in a complete-tracker timing. Detector inference and video decoding should be measured separately and included explicitly in any pipeline claim.

[TrackEval](https://github.com/JonathonLuiten/TrackEval) provides standard tracking metrics for a separate evaluation harness. The [MOT17 archive](https://motchallenge.net/data/MOT17/) can support local research evaluation under its dataset terms; its submission service is closed. No dataset downloader or TrackEval adapter is included here.

For broader appearance-based or detector-integrated workflows, see [Similari](https://github.com/insight-platform/Similari) and [Ultralytics Inference](https://docs.ultralytics.com/inference/). For a stream whose associations are already supplied, the lower-level [motion-estimation example](TRACKING.md) exposes direct control over state and covariance.
