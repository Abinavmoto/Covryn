# Multi-object tracking

`MultiObjectTracker` accepts unordered axis-aligned detections and maintains local track IDs across timestamped frames. It combines a linear motion model, innovation gating, global assignment and an explicit track lifecycle. Inputs can come from any detector that provides boxes in a consistent coordinate system. The default mode preserves single-stage association; optional confidence thresholds add weak-detection recovery, birth suppression and bounded lost-track reactivation.

The tracking component requires no neural runtime, model weights, video decoder, OpenCV or assignment-library dependency. Python uses the package's existing NumPy dependency. Native Rust users enable the optional `tracking` Cargo feature; it is disabled by default for the core crate. Standard Python wheels include it. The optional Gaussian-likelihood metric changes the ranking of gated pairs; the default metric remains normalized innovation squared (NIS).

## Video profile

Use this opt-in profile with a scored detector running at a fairly regular
cadence. It expects the predicted and observed boxes to overlap. This profile
ships in [v0.2.0](INSTALLATION.md#python-wheels). Existing callers keep the
original settings until they select it.

```python
from covryn import MultiObjectTracker

tracker = MultiObjectTracker.for_video(width=1920, height=1080, fps=30)
tracker.update(0.0, [[240, 100, 320, 260]], scores=[0.93])
tracks = tracker.update(1/30, [[245, 100, 325, 260]], scores=[0.88])
print([(t.id, t.confirmed, t.observed) for t in tracks])  # [(1, True, True)]
```

In Rust use `MultiObjectTracker::for_video(1920, 1080, 30.0)?`. Pass boxes in
source pixels and the actual timestamp of every update. Use the expected rate
of **processed** frames. If a 30 fps camera produces detections at 10 fps, use
10. Setting this too high can retire tentative IDs before confirmation.
Keep dimensions fixed for the stream. The camera can still move in ways the
constant-velocity model cannot predict.

| Setting | Video profile |
| --- | --- |
| Association | Class and NIS gates, then overlap assignment |
| Detection scores | High ≥ 0.50, low ≥ 0.10 and < 0.50, birth ≥ 0.60 |
| Confirmation and lifetime | Two hits, active for 1.5 / fps seconds, confirmed IDs retained until max(1.5 seconds, active duration) since last sighting |
| Reactivation | High score, predicted IoU ≥ 0.20, and positive high-pass benefit |
| Reference noise | Measurement variance 4, initial velocity variance 40,000, acceleration density 900, size density 100 |
| Scale and capacity | Multiply those four values by (longer image side / 416)². NIS gate 400. Capacity 256 tracks and 256 detections |

The first match after a dropped frame may require reactivation. An active
tentative ID cannot survive that gap. Retention also consumes tracker capacity.
Fast movement, abrupt changes of direction or low frame rates can leave no
overlap. Validate on your own recordings before using this profile for counts.

### Shared motion in scored video

Use `MultiObjectTracker.for_video(width=1920, height=1080, fps=30, shared_motion=True)`
or Rust's `MultiObjectTracker::for_shared_motion_video(1920, 1080, 30.0)?`.
For replay or counting pass `--video-fps 30 --shared-motion`. Use this
option alone with meaningful confidence scores.

When most boxes move together, a small target can lose all overlap with its
prediction. Covryn first matches strong detections to active tracks. At
least three confirmed tracks seen in the preceding update must match to
estimate a shift. For each axis, take the median observed centre minus
predicted centre. Apply the resulting translation to all predictions,
including lost tracks. Only the final assignment updates measurements,
hit counts, colours and the detection links returned by `associations()`.
With insufficient evidence the shift is zero.

The profile uses a high-pass and reactivation floor of 0.15 and allows a
score of 0.50 to start a tentative ID. Confirmation still takes two hits.
For measurement variance R and processed rate f, initial velocity variance
is R × f², acceleration density is 0.002 × R × f³, size density is 0.5 × R × f
and independent centre noise density is 0.1 × R × f. Updates use actual
elapsed seconds.

Velocities describe motion relative to the estimated shift. The filter
treats that shift as given. A conveyor carrying several parts together
can mimic camera movement. Rotation, zoom, depth and parallax need
separate handling. See the [scored video results](../benchmarks/mot/IDENTITY.md).

### When scores are unusable

Some detectors emit a preselected list of boxes with placeholder scores.
Inspect the detector contract and score distribution before choosing a policy.
If every row is a real candidate, you can use
`MultiObjectTracker.for_video(width=1920, height=1080, fps=25, unscored=True)`
or Rust's `MultiObjectTracker::for_unscored_video(1920, 1080, 25.0)?`.

All rows enter the first pass. Birth and reactivation allow a score of zero.
Overlap is independent of confidence. Class, motion, overlap and optional
colour checks still apply, and confirmation takes two hits. Original scores
remain validated in [0, 1] and visible on the track. A `high_confidence` association
identifies the pass even when the stored score is zero. Python callers
without scores can also omit `scores` (defaults to one per box).

Keep the scored profile if zero means reject or padding. Passing raw detector
proposals in unscored mode can produce false tracks and exhaust capacity.
Covryn never selects a mode from the scores it happens to see in a frame.

### Crowded scenes with frequent gaps

If the boxes have already been selected and motion is fairly smooth, try
joint assignment. Use the processed frame rate and source dimensions.

```python
from covryn import MultiObjectTracker

tracker = MultiObjectTracker.for_video(
    width=1920, height=1080, fps=25, unscored=True, dense=True,
)
```

Rust callers use `MultiObjectTracker::for_dense_video(1920, 1080, 25.0)?`.
Replay and counting accept `--video-fps 25 --unscored --dense`. This mode
cannot be combined with observation recovery.

An active neighbor can take the only box that fits a returning track.
Dense mode gives active and retained tracks one shared assignment. The
best prediction can recover its ID even when an active match is possible.
Recent observations have a small advantage. This can also revive an old
identity on a different object after a long gap.

- Each pair must pass the class and motion gates. Start with predicted
  IoU minus 0.10 and the usual optional colour cost. Subtract 0.10 for
  tentative tracks, up to 0.12 for time since the first expected update
  (linear over 0.4 seconds), and `0.05 × min(NIS / 12, 1)` for disagreement
  in centre and size. Maximize total positive benefit.
- At the 416-pixel reference size, measurement variance stays at 4.
  Initial velocity variance is 250, acceleration density 6.25 and size
  density 10. Independent centre random walks add variance 4 per second
  on each axis so small position errors have less effect on velocity.
  Multiply each by (longer image side / 416)².
- Two observations still confirm an ID. Active age stays at 1.5 / fps
  seconds. Retain confirmed tracks for up to the greater of 2.5 seconds
  and the active age. The limits are 512 tracks including lost IDs and
  256 detections per frame.

See the [MOT20 results and failure cases](../benchmarks/mot/IDENTITY.md).
Keep the scored profile for meaningful detector confidence. Test turns,
stops and crossings before relying on this preset for counting.

### When motion can stop behind a guard

Set `observation_recovery=True` on the Python video factory or call
`.with_observation_recovery()?` on a Rust overlap tracker. This option is
independent of score handling. It only affects confirmed, lost tracks.
Active tracks still get first choice.

If predicted IoU fails the reactivation floor within one second of the last
sighting, compare the detection with the last **observed** box. For IoU of
at least 0.60, try half that IoU in the usual reactivation and assignment
checks. The motion gate, class rules and expiry deadline stay in effect.
This can recover a part that stopped or turned while hidden. A different
part appearing in the same location can inherit its ID. For a directional
counter this can suppress a legitimate second count.

See the [equal-weight comparison and recovery controls](../benchmarks/mot/ROBUSTNESS.md)
before enabling either option.

### Overlap assignment

For custom tuning, pass `overlap=OverlapConfig()` together with
`two_stage=TwoStageConfig(...)` to the Python constructor. Rust callers use
`MultiObjectTracker::with_overlap(config, stage, overlap)`. This selects only
the matching rule. Use the factory above to also set the video noise,
thresholds and lifetime. The Gaussian likelihood ranking option is incompatible
with overlap mode. In Rust `overlap_config()` identifies this mode, while
`association_metric()` reports the Mahalanobis metric used for gating.

For each eligible prediction and detection pair compute a benefit.

- High confidence and reactivation use `IoU × score − high_min_iou` by
  default. Set `weight_by_confidence=False` to omit the score multiplier.
  The default floor is 0.20. When both RGB samples are present, subtract
  the normalized colour penalty described below.
- Low confidence uses `IoU − low_min_iou` with a default floor of 0.50.
  These matches can maintain confirmed active tracks only.

A pair needs strictly positive benefit. The assignment maximizes total
benefit separately in each pass. An unmatched track contributes zero.
This lets one strong match win over two marginal ones. Ordinary NIS and
Gaussian likelihood modes continue to maximize eligible match count first.

See the [MOT17 video comparison](../benchmarks/mot/VIDEO.md) for the
development split, validation and failure cases.

## Native Rust usage

Enable `features = ["tracking"]` on the `covryn` dependency. The public types are in `covryn::tracking`: `MultiObjectTracker`, `TrackerConfig`, `TwoStageConfig`, `OverlapConfig`, `AssociationMetric`, `AssociationDiagnostics`, `DetectionAssociation`, `AssociationStage`, `Detection`, `BoundingBox` and `TrackedObject`.

The [native example](../examples/multi_object_tracking.rs) shows unordered detections, confirmation and a short occlusion:

```bash
cargo run --locked --release --features tracking --example multi_object_tracking
```

`MultiObjectTracker::update(timestamp_s, &detections)` returns a `Result<Vec<TrackedObject>, TrackingError>`. Handle capacity and numerical errors explicitly; a failed frame leaves the preceding tracker state, lost pool and diagnostics intact. `MultiObjectTracker::new(config)` retains the original single-stage behavior. Use the separate constructor to enable confidence-based association without changing existing `TrackerConfig` struct literals:

```rust
use covryn::tracking::{MultiObjectTracker, TrackerConfig, TwoStageConfig};

let mut tracker = MultiObjectTracker::with_two_stage(
    TrackerConfig { max_age_s: 0.4, ..TrackerConfig::default() },
    TwoStageConfig { max_lost_age_s: 2.0, ..TwoStageConfig::default() },
)?;
```

## Python usage

```python
from covryn import MultiObjectTracker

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

Invalid input, invalid timestamps and capacity overflow fail without committing any part of that frame. A subsequent valid update can reuse the failed frame's timestamp. `reset()` clears the tracks, diagnostics and time and restarts local IDs while keeping the configured policy. Namespace IDs by stream and reset epoch when combining outputs from independent streams. The existing `filterpy_rust` import remains supported.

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

### Default single-stage policy

With `two_stage=None`, each frame follows the existing policy:

1. Expire tracks whose time since the last observation is **greater than** `max_age_s`, before matching new detections.
2. Predict each remaining track to the new timestamp.
3. Score candidate observations `[center_x, center_y, width, height]` using normalized innovation squared (squared Mahalanobis distance).
4. Exclude pairs above the configured gate. Pairs with two known, different class labels are also excluded; an unknown label does not block a match.
5. Use global Hungarian assignment to maximize the number of valid matches, then minimize their total association cost (NIS by default).
6. Correct matched tracks, retain unmatched predictions, and create tracks for unmatched detections. A new track is immediately confirmed when `min_hits=1`; otherwise it begins as tentative.

The gate excludes an association; it does not discard an unmatched detection. False positives can therefore create new tracks. Apply a detector-score policy upstream if the application requires one. Scores are metadata and are never converted automatically to measurement covariance.

A return after expiry creates a new local ID. Confirmation is based on total observations, not consecutive hits. These semantics differ from some SORT-family implementations; this component does not claim to reproduce a particular tracker.

### Optional confidence policy

```python
from covryn import MultiObjectTracker, TwoStageConfig

tracker = MultiObjectTracker(
    max_age_s=0.4,
    min_hits=2,
    two_stage=TwoStageConfig(
        low_confidence_threshold=0.1,
        high_confidence_threshold=0.6,
        new_track_threshold=0.7,
        max_lost_age_s=2.0,
        min_reactivation_iou=0.2,
    ),
)
```

The confidence policy uses two score buckets, with an active-before-lost cascade in the high-confidence bucket. All passes use the same class compatibility and motion gate as the default tracker. Without overlap mode, global assignment maximizes valid match count and then minimizes the selected association cost within each pass.

1. Expire tentative tracks whose observation age exceeds `max_age_s` and confirmed tracks whose observation age exceeds `max_lost_age_s`. Predict the retained tracks to the current source timestamp. Retained confirmed tracks whose observation age exceeds `max_age_s` are lost.
2. Match detections with `score >= high_confidence_threshold` against active tracks, including tentative tracks.
3. Match remaining high-confidence detections against retained lost tracks. By default these pairs must also meet the predicted-box intersection-over-union (IoU) threshold. [Optional observation recovery](#when-motion-can-stop-behind-a-guard) can also use the last observed box. An accepted match restores the original ID to active output.
4. Match detections with `low_confidence_threshold <= score < high_confidence_threshold` against still-unmatched **confirmed active tracks**. These observations can maintain an established track through a confidence dip. They cannot confirm tentative tracks or reactivate lost tracks.
5. Create tracks only for unmatched detections with `score >= new_track_threshold`. Ignore smaller scores for birth. Scores below the low threshold participate in no association pass.

Every detection is validated before these decisions, including ignored detections. All input rows count against `max_detections`. Confidence thresholds never replace measurement covariance or weaken the numerical validation.

| Score range | Association use | New track allowed? |
| --- | --- | --- |
| Below `low` | None | No |
| `low <= score < high` | Unmatched confirmed active tracks | No |
| `high <= score < new_track` | Active tracks, then eligible lost tracks | No |
| `score >= new_track` | Active tracks, then eligible lost tracks | Yes, if unmatched |

Threshold equality is inclusive at the lower boundary. The required order is `0 <= low <= high <= new_track <= 1`; equal low and high thresholds leave the low-confidence bucket empty. Thresholds and IoU must be finite, and IoU must lie in `[0, 1]`. Native validation runs when the tracker is created; the Python `TwoStageConfig` is an immutable value object.

Active tracks have priority even when a lost track would have a smaller innovation distance. This deliberate policy limits observations being taken by old predictions with growing uncertainty. It can still choose the wrong physical identity when detections are ambiguous. The defined cascade and lifecycle are specific to this library and do not claim exact ByteTrack compatibility.

### Lost tracks and recovery window

`max_lost_age_s` is the maximum time **since the last matched observation**, not an additional duration after active expiry. It must be finite and at least `max_age_s`. With `max_age_s=0.4` and `max_lost_age_s=2.0`, a confirmed track is active through an observation age of 0.4 seconds, retained but hidden above 0.4 through 2.0 seconds, and expired above 2.0 seconds. Boundary comparisons are strict: a detection at exactly the maximum retained age can still reactivate an eligible track.

`update()` returns active tracks only. `lost_tracks()` exposes retained confirmed snapshots at the timestamp of the last successful frame; querying it neither advances time nor performs prediction. A lost snapshot has `observed=False`. Once a track expires, later observations cannot revive its ID. A new qualifying detection creates a new ID.

Active and lost tracks share `max_tracks`. Retention therefore trades storage and association work for an opportunity to recover an ID. If a new birth would exceed that shared capacity, the whole frame fails; the tracker does not silently evict retained tracks. Set the retention horizon and capacity for the expected stream, and handle a capacity error explicitly.

Motion, class and IoU checks constrain recovery; they do not establish identity. Longer gaps, abrupt motion, camera movement and similar objects can invalidate prediction. `min_reactivation_iou=0` removes the extra lost-track gate. Class and innovation gates and any enabled overlap floors still apply. Tune recovery on separate evaluation data rather than increasing the window to mask ID errors.

## Optional RGB observations

Motion remains the default. To use color with either association metric,
supply one RGB byte triple or `None` per input row, in the original box order.

```python
from covryn import MultiObjectTracker

tracker = MultiObjectTracker()
boxes = [[0, 0, 10, 10], [2, 0, 12, 10]]
tracker.update(0, boxes, appearance_rgb=[[44, 102, 221], [250, 252, 255]])
tracker.update(0.1, boxes, appearance_rgb=[[250, 252, 255], [44, 102, 221]])
print([(a.detection_index, a.track_id) for a in tracker.associations()])
# [(0, 2), (1, 1)]
```

In Rust use `update_with_appearance(timestamp_s, detections, colors)` with
`colors: &[Option<[u8; 3]>]`. The original `Detection` type is unchanged.
Validation and failed updates preserve the previous color estimates along
with the rest of the tracker state.

With NIS or Gaussian likelihood ranking, for pairs passing all gates, add
`4 × min(1, sum((sample - estimate)²) / 255²)` to the ranking cost.
The sum is over RGB channels. This bounded heuristic cannot reopen a rejected
edge or change the maximum number of eligible matches within a pass.
In overlap mode the high pass instead subtracts one quarter of this cost
from the overlap benefit. Colour disagreement can then prevent a match.
Colour does not change the process model or measurement variance.
The first available color initializes the estimate. Subsequent observations
move each channel 20% of the way toward the sample. In two-stage mode weak
matches neither use nor update color. Ordinary updates, predictions and
missing samples leave stored estimates alone. Reset or expiry removes them.

A pair with either color missing gets zero extra cost. This can favor a
missing sample over a conflicting one. Background, occlusion, illumination
and abrupt appearance changes can mislead matching. Choose motion alone
where color is unreliable. The constants above are experimental heuristics.
See [the controls and timings](../benchmarks/detection/appearance.md).

## Association diagnostics

### Choosing the association metric

```python
tracker = MultiObjectTracker(
    association_metric="gaussian_likelihood",
    two_stage=TwoStageConfig(),  # Optional; the metric also works in single-stage mode.
)
```

`association_metric` accepts exactly `"mahalanobis"` (the default) or
`"gaussian_likelihood"`. For predicted measurement covariance `S` and innovation
`r`, the two costs are:

| Metric | Cost for an eligible pair |
| --- | --- |
| `mahalanobis` | `rᵀ S⁻¹ r` (NIS) |
| `gaussian_likelihood` | `rᵀ S⁻¹ r + log(det(S))` |

The latter is twice the Gaussian negative log likelihood, omitting the common
four-dimensional constant. The Cholesky factor already used for NIS supplies
the log determinant as `2 * sum(log(diagonal(L)))`; no explicit inverse or
determinant is formed. Class, NIS and lost-track IoU gates are unchanged. The
log determinant only changes assignment ranking. In particular, a high cost
does not independently reject a valid edge: maximum valid cardinality still
has priority.

NIS alone divides residuals by uncertainty. An old prediction with growing
covariance can therefore look attractive even when a recently observed track
is the better explanation. The likelihood cost also accounts for covariance
volume. It can reduce that specific form of identity theft, but depends on
useful uncertainty calibration and can prefer the wrong recent track when an
older object truly returns. It does not supply appearance evidence, solve
ambiguous crossings, or implement OC-SORT/ByteTrack. Tune and compare on held-out
recordings before adopting it for an application.

With the current shared measurement covariance, `log(det(S))` is constant for
all candidate detections of a given track. If every candidate track is matched,
its total contribution is therefore constant across complete assignments. This
policy principally changes which tracks win when detections are scarce; it
does not add a direction or appearance cue for equal-count crossings.

Likelihood costs can be negative. A single affine transformation of all valid
costs in an assignment pass places them in the solver's nonnegative range.
This preserves the minimum-cost solution at fixed cardinality. Per-row offsets
would not preserve that solution when some tracks go unmatched and are not used.
Existing Mahalanobis scoring keeps its original normalization and tie behavior.

Rust callers use `MultiObjectTracker::with_association_metric(config, metric)`
or `MultiObjectTracker::with_two_stage_and_association_metric(config, stage, metric)`
with `AssociationMetric::GaussianLikelihood`. Existing constructors retain
`AssociationMetric::Mahalanobis`. `association_metric()` reports the native
configuration, and `reset()` preserves the selected policy.

### Exact detection assignments

```python
tracks = tracker.update(timestamp_s, boxes, scores=scores, class_ids=class_ids)
for assignment in tracker.associations():
    original_box = boxes[assignment.detection_index]
    print(assignment.track_id, assignment.stage, original_box)
```

`associations()` returns an immutable tuple of `DetectionAssociation` records,
ordered by the original zero-based detection index. Each consumed detection
has exactly one record; each currently observed track has exactly one record.
Indices refer to the input order before confidence filtering or association.
They are not indexes into the returned tracks, which are ordered by track ID.

| Field | Meaning |
| --- | --- |
| `detection_index` | Row of the exact original `boxes` input consumed in this frame |
| `track_id` | Local ID assigned to that row |
| `stage` | `birth`, `single_stage`, `high_confidence`, `low_confidence` or `reactivation` |

Predicted tracks and suppressed/ignored detections have no assignment record.
Births and lost-track reactivations do. Querying the method never advances time.
A successful empty frame clears the records; a failed frame preserves records
from the last successful frame, just like diagnostics. `reset()` clears them.
An old Python snapshot remains unchanged after later updates.

Rust returns `&[DetectionAssociation]` and uses the `AssociationStage` enum for
the stage. Applications should consume the records together with that successful
frame's timestamp and stream/session identifiers. Use them to join detector
attributes, masks or input provenance to track IDs; a filtered bounding box
need not equal the box that produced it. The records report the algorithm's
decision, not verified physical identity.

### Frame counts and lifecycle

```python
decisions = tracker.diagnostics()
print(decisions.high_confidence_matches, decisions.low_confidence_matches)
print(decisions.reactivated_track_ids, decisions.expired_track_ids)
lost = tracker.lost_tracks()
```

The Python method returns an immutable `AssociationDiagnostics` snapshot with ID tuples. Rust returns a reference to its owned diagnostics. Both describe the last successful frame, or zero counts and empty IDs before the first frame and after reset. Reading diagnostics changes no tracker state. Failed frames preserve the preceding diagnostics as well as state, IDs and timestamp.

| Field | Meaning |
| --- | --- |
| `single_stage_matches` | Matches under the default policy; zero in two-stage mode |
| `high_confidence_matches` | High-confidence matches, including lost-track reactivations |
| `low_confidence_matches` | Low-confidence updates of confirmed active tracks |
| `ignored_detections` | Detections below the low threshold |
| `suppressed_births` | Unmatched detections below the birth threshold, including ignored detections |
| `new_track_ids` | IDs first created in this frame |
| `reactivated_track_ids` | Retained lost IDs matched back into active output |
| `lost_track_ids` | Entire retained lost pool after this frame, not just new losses |
| `expired_track_ids` | IDs removed during this frame because their retention limit was exceeded |

## Configuration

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
| `max_age_s` | Maximum observation age for active output; default mode expires the track afterward, while two-stage mode may retain a confirmed track as lost |
| `min_hits` | Positive total-observation count required for confirmation |
| `max_mahalanobis_squared` | Finite nonnegative gate on the four-dimensional innovation score |
| `acceleration_spectral_density` | Center process-noise intensity, coordinate units squared per second cubed |
| `size_spectral_density` | Width/height process-noise intensity, coordinate units squared per second |
| `measurement_variance` | Positive shared diagonal variance for center, width and height observations |
| `initial_velocity_variance` | Initial center-velocity variance, coordinate units squared per second squared |

The remaining noise intensities, gate and age values must be finite and nonnegative. Defaults illustrate pixel coordinates; calibrate them for detector errors, motion and sampling. The four-dimensional gate is not the same threshold as the two-dimensional center example in [Motion estimation](TRACKING.md).

`TwoStageConfig` defaults are `low_confidence_threshold=0.1`, `high_confidence_threshold=0.6`, `new_track_threshold=0.7`, `max_lost_age_s=3.0` and `min_reactivation_iou=0.1`. If the tracker's `max_age_s` exceeds 3.0, increase `max_lost_age_s` when enabling the optional policy.

Configured capacities bound state and assignment work. Storage is heap allocated and grows with retained tracks, including the lost pool. For one assignment pass with `T` candidate tracks and `D` candidate detections, the dense cost matrix contains `T * (D + T)` numbers. The rectangular solver has worst-case time proportional to `T² * (D + T)`; separated scenes can be substantially easier than crowded scenes. The confidence policy runs up to three passes and reuses the per-track innovation factors across them. Set limits for the expected scene and measure on the intended hardware; this component makes no allocation-free or hard real-time claim. Each camera or independent coordinate stream uses its own instance, leaving sharding and scheduling to the application.

## Refine recorded boxes in Python

This experimental option is off by default. Replay a single recorded
session at its processed frame rate. Choose the command that fits the
detector. Use the second only for preselected candidates with unreliable
scores.

```sh
covryn-replay detections.jsonl --video-fps 30 --shared-motion --refine > scored.jsonl
covryn-replay detections.jsonl --video-fps 25 --unscored --dense --refine > dense.jsonl
```

`--refine` delays output by up to four updates. That is 160 ms at a
steady 25 fps, plus processing time. Use it only on offline or recorded
video. It is not for live tracking. The live tracker, velocity, detection
links and counting command continue to use the original box. Without
`--refine`, replay output is unchanged.

Each refined output frame carries `"refinement": "fixed_lag_4"`. Each
confirmed, observed track keeps `bbox` and the same track ID, and adds
`refined_bbox` in source pixels and `refinement_frames` (0–4 later
observations used). A zero means the two boxes are identical. Missing
observations, large timing changes and possible image truncation stop
the correction. Remaining frames flush at end of input. Boxes can still
extend outside the image.

A wrong assignment can affect earlier boxes. Check the
[per-video results and failed recall check](../benchmarks/mot/LOCALIZATION.md)
before using this on another detector.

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

### Association-policy comparison

```bash
python examples/association_policy.py
python examples/association_policy.py --output benchmark-output/association_policy.json
```

This deterministic comparison feeds identical detections to both metrics and
uses exact assignment records for reference diagnostics. It retains the input
fingerprint, configuration and source hashes. Reference labels are consumed
only after tracker output. The scenarios include an uncertain stale prediction
competing with a recently observed object, plus control and ambiguous scenes.
These are targeted synthetic regression cases; they establish neither HOTA/
IDF1 on camera data nor a universal advantage for the likelihood metric.

The [contributor task guide](CONTRIBUTOR_TRACKING_TASKS.md) defines the next
same-detection evaluations, optional connectors and event applications.

### Reproducible confidence-policy comparison

The [confidence-policy example](../examples/two_stage_tracking.py) compares both modes on identical timestamped numeric detections. It includes a weak-confidence interval, three low-score clutter detections per frame, a gap longer than active retention but shorter than lost retention, and a separate scene with two crossing pairs. Input fingerprints cover the exact values passed to each tracker. Reference labels are used only after output, and overlapping comparisons without a unique assignment remain unscored.

```bash
python examples/two_stage_tracking.py
python examples/two_stage_tracking.py --output benchmarks/two_stage_tracking_results.json
```

The report records per-reference emitted IDs and observed ID changes, births, expirations, reactivations, confidence-pass counts, capacity use and synthetic clutter observations. It separates ambiguous or unmatched reference rows from scored rows. ID changes include intentional expiry. These are regression diagnostics, not HOTA or IDF1. The fixture contains no detector inference, camera data, video processing or runtime measurement.

The [recorded result](../benchmarks/two_stage_tracking_results.json) for the 50-frame weak-detection/clutter/occlusion scene contains 190 identical input detections for each mode:

| Regression diagnostic | Single stage | Two stage with lost retention |
| --- | ---: | ---: |
| Unambiguously scored target observations | 40 / 40 | 40 / 40 |
| Distinct IDs emitted for the target | 2 | 1 |
| Observed target ID changes, including return after expiry | 1 | 0 |
| Total new tracks, including clutter | 5 | 1 |
| Observed output rows associated with known synthetic clutter | 150 | 0 |
| Retained-track reactivations | 0 | 1 |

The two-stage tracker used all ten weak target observations to maintain the established track, suppressed weak clutter births, and reactivated its retained ID after the gap. The baseline's ID change follows its configured expiry policy. This fixture demonstrates those selected behaviors; it does not isolate confidence thresholds from the added retention window or predict the improvement on a real detector stream.

In the 41-frame crossing fixture, each mode creates four tracks and records zero ID changes on the 152 uniquely scored observations. Twelve overlapping reference rows remain unscored in both modes. Reporting those exclusions avoids treating indistinguishable boxes as evidence of correct physical identity.

### Deployment evaluation

This motion-based component has no appearance embedding, re-identification model or camera-motion compensation. Nearby objects with similar motion or size, crossings, changing class predictions and prolonged occlusion can change IDs. Output stability in a separated synthetic scene does not establish identity preservation in a difficult real scene.

Keep coordinate transforms consistent when crops or resolutions change. Use separate evaluation data to tune noise and lifecycle parameters. Compare tracking quality as well as runtime, and include prediction, gating, assignment and lifecycle processing in a complete-tracker timing. Detector inference and video decoding should be measured separately and included explicitly in any pipeline claim.

The [MOT17 benchmark](../benchmarks/mot/README.md) compares Covryn, ByteTrack
and OC-SORT on identical public detections. It reports HOTA, IDF1, MOTA,
switches, misses and false positives using TrackEval. The optional runner
requires a separate dataset download. Treat these training-split results
as a baseline and validate on recordings from your own use case.

For broader appearance-based or detector-integrated workflows, see [Similari](https://github.com/insight-platform/Similari) and [Ultralytics Inference](https://docs.ultralytics.com/inference/). For a stream whose associations are already supplied, the lower-level [motion-estimation example](TRACKING.md) exposes direct control over state and covariance.
