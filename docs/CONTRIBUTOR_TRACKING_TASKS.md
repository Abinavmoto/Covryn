# Volunteer work: connectors and tracking applications

**Plan date: 15 December 2026. Team: two volunteers. Sources: public videos or a
webcam.** Build one shared demonstration: a tabletop directional counter for
bottles or cups. Then reuse its input and event interfaces for zone occupancy
and dwell. Core maintainers own the tracking algorithms; volunteers build the
inputs, replay evidence and applications around them.

Covryn currently provides an alpha Rust/Python estimation and association
engine. See [Multi-object tracking](MULTI_OBJECT_TRACKING.md) for its API. The
connector envelope and applications below are proposed work; this guide does
not claim that the webcam adapter or counting demonstration is implemented.

## First demonstration and ownership

Place a stationary webcam above or beside a table. Move a bottle or cup across
a visible line, pause near it, move back in the opposite direction, and briefly
occlude it. Start with one object and add a second after the first path works.
Use an existing pretrained detector only after confirming that its actual class
map includes the chosen object, such as `bottle` or `cup`. Keep that class map in
the recording manifest. A generic detector cannot be assumed to recognize a
custom industrial part or vial.

The intended pipeline is **video/webcam → detector → Covryn → crossing events
and a local report**. The tabletop exercise is a proxy for a future industrial
conveyor application. It does not establish production counting accuracy,
industrial camera suitability or performance on a real conveyor.

| Owner | Scope | First reviewable result |
| --- | --- | --- |
| Core maintainers | Motion, uncertainty, gating, assignment, lifecycle and native performance | Tested algorithm changes and documented interfaces |
| Volunteer 1 | Python video/webcam input and detector adapter | Detection JSONL, source manifest and a small geometry check |
| Volunteer 2 | Replay, independent manual labels and counting application | Directional events, a count/error report and a reproducible failure clip |

These packages do not assume either volunteer's experience or weekly
availability. Start with the smallest runnable Python example, then add each
acceptance case. Each contributor can use the same generated detection fixture
while camera/detector work is underway.

## Copy these two assignments to the volunteers

### Volunteer 1 — Video/webcam and detector adapter

Build a Python example that reads a permitted public video file or a webcam and
runs one chosen pretrained detector. Call its **detection/prediction operation**,
not its `track()` operation: Covryn must own the associations. Restore boxes to
original-image pixels, preserve detector scores and class labels, and emit one
JSONL record per successfully processed frame, including empty detections. Keep
source timestamps and record skipped frames or failures separately.

Deliver the example, optional dependency setup, `detections.jsonl`, a manifest,
and a short README. Include a generated geometry fixture so someone can check
resize/letterbox conversion without downloading a model. The JSONL must replay
through Covryn without the detector or video stack. Suggested location:
`examples/connectors/`. Complete the recorded-file path first, then use the same
adapter contract for webcam capture.

### Volunteer 2 — Replay, labels and tabletop counter

Build a Python example that reads Volunteer 1's JSONL, runs Covryn, and produces
left-to-right and right-to-left crossing events plus a local report. Start with
generated detections so this work is independent of the detector. Define the
crossing line, point on the object, hysteresis and maximum observation gap.
Use confirmed observations as event evidence; predictions alone must not count.

Independently label object identities and crossings in the small shared clips.
Record misses, false counts, duplicate counts and identity changes. Replay the
same detections under Covryn's default, confidence and optional likelihood
policies without tuning on held-out clips. Deliver `events.jsonl`, a count/error
table, annotations, configuration and one command to reproduce the result.
An annotated overlay is useful after the file outputs work. Suggested location:
`examples/applications/`. Reuse this interface for the second application,
zone occupancy/dwell.

The accompanying algorithm development adds optional
`association_metric="gaussian_likelihood"` and exact input-to-track association
records. The default remains `"mahalanobis"`. Record the installed commit and
follow its API guide; the optional policy still needs real-recording evaluation.

## Shared recordings and manual labels

Plan **6–10 clips of roughly 30–60 seconds each** as an initial collection target,
not a completion promise or a statistical sufficiency claim. Webcam clips of
tabletop objects are sufficient. Public videos are another option when the
source and permitted use are recorded. Public accessibility alone does not
establish permission to redistribute a video.

Cover these cases across the collection:

- A single object crossing in each direction.
- A pause and small movements near the line, without a true crossing.
- A genuine reversal and another crossing after returning to the other side.
- Two objects close together, with briefly overlapping boxes.
- A short occlusion, followed separately by an absence beyond retention.
- An empty scene, a weak detection interval and a declared frame-drop replay.

Split by whole clip into tuning and held-out evaluation before changing
thresholds. Do not use neighboring frames from the same action as independent
training and evaluation evidence. Both volunteers should retain the same frozen
input clips and detection files, identified by SHA-256.

For each clip record its webcam origin or public URL, retrieval/recording date,
source and rights information, video hash and detection-file hash. Keep a small
manual label file with visible object IDs, annotated frame/time ranges,
crossing direction and time or interval, and ambiguous/occluded intervals.
Choose a counting rule before annotation. Do not derive the expected crossings
from the tracker output being tested.

These small manual labels support event error and annotated identity-continuity
reports. HOTA/IDF1 additionally require the evaluator's appropriate complete
annotations and rules; do not label a sparse manual diagnostic as those metrics.

## Shared connector contract: DetectionFrame v1 proposal

Use one JSON object per successfully processed frame. Preserve the existing
`timestamp_s` and `detections` payload so one chronological stream can run
through [`examples/multi_object_tracking.py`](../examples/multi_object_tracking.py).
The additional fields below are a proposed connector envelope. The current
example ignores them; it does **not** validate this envelope or multiplex
streams.

```json
{
  "schema_version": "covryn.detection-frame.v1",
  "stream_id": "tabletop-webcam-01",
  "session_id": "recording-20261215-a",
  "frame_id": 84,
  "timestamp_s": 2.8,
  "frame_size": [1280, 720],
  "detections": [
    {
      "bbox": [260.0, 180.0, 304.0, 238.0],
      "confidence": 0.82,
      "class_id": 0
    }
  ]
}
```

The example's class `0` is only a placeholder. The adapter must use and record
its chosen model's actual class mapping; it must not assume that `0` means a
bottle or cup.

| Field | Connector rule |
| --- | --- |
| `schema_version` | Exact supported version string. |
| `stream_id` | Nonempty identifier for the video/webcam coordinate stream. |
| `session_id` | Nonempty identifier changed on reset or a change to the time/coordinate convention. |
| `frame_id` | Nonnegative source-frame integer, strictly increasing within a session; report gaps. |
| `timestamp_s` | Finite, nonnegative source time in seconds, strictly increasing within a session. Record its origin and clock convention. |
| `frame_size` | Positive integer `[width, height]` of the image used for box coordinates. |
| `detections` | List in original input order; `[]` means inference succeeded and found nothing. |
| `bbox` | Finite `[left, top, right, bottom]` in original-image pixels with positive width/height. |
| `confidence` | Finite score in `[0, 1]`; preserve its detector-defined meaning. It is not automatically a probability or a measurement variance. |
| `class_id` | Unsigned 32-bit integer or `null`, interpreted through the fixed manifest class map. |

Use x increasing rightward and y downward. Undo normalization, resize, crop
origin and letterbox padding before tracking. Test a nonsquare image with known
boxes. Document border clipping, reject boxes that become degenerate and keep
one coordinate convention within a session.

Record score filtering and nonmaximum suppression settings. Preserve candidates
down to the tracker low threshold when supported. For example, filtering every
score below `0.6` upstream prevents a tracker with
`low_confidence_threshold=0.1` from using its weaker observations. Any top-k or
capacity truncation must be explicit, deterministic and counted.

### Source time, empty frames and failures

- Use video presentation timestamps where verified. Frame index divided by FPS
  is an acceptable documented assumption for a known constant-rate file.
  File-processing time is not video time.
- For a webcam, retain a source timestamp when available; otherwise document a
  monotonic capture-clock fallback. Inference completion time is not capture
  time. Bound the queue and report deliberate frame drops and delay.
- Process in source order. Report duplicate/late frames rather than adding an
  epsilon to timestamps. If a reconnect resets time, start a new session.
- Emit `[]` only for successful inference with no detections. Decoder failure,
  missing frames and failed inference go into a separate source-health log.
  The next valid update retains the actual elapsed source time.
- Use one tracker per `(stream_id, session_id)`. Namespace local IDs with both
  values because numeric IDs repeat across streams and after reset.
- Validation, capacity and numerical errors leave a frame uncommitted. Record
  the error and stop or skip it under a declared policy. Do not publish the
  previous snapshot as a fresh result after failure.

### Preserve the actual association

On revisions with the new API, `tracker.associations()` returns a tuple of
`DetectionAssociation(detection_index, track_id, stage)` sorted by original
input index. Stage values are `birth`, `single_stage`, `high_confidence`,
`low_confidence` and `reactivation`.

Use this mapping to attach an input detection's attributes or crop to the track
that consumed it. A second nearest-box/IoU matcher can disagree because filtered
boxes differ from input boxes. Only consumed detections have records: ignored
or suppressed detections and unmatched predictions do not. The snapshot is
from the last successful update. Successful empty frames and reset clear it;
failed updates preserve the prior snapshot. Publish it only after success.

Annotation IDs must remain outside tracker inputs. The example's optional
`reference_id` is diagnostic metadata. Labels attached only to detections cannot
measure objects the detector missed; standard evaluation needs independent
annotations for those frames too.

## Acceptance gates for the first demonstration

### Adapter and replay

1. Known boxes survive resize/padding/inverse conversion within a declared
   tolerance. Include nonsquare frames, border boxes and an empty result.
2. The confirmed model classes and low-score candidates reach Covryn with
   documented filtering only. Preserve their original row indices.
3. Empty detections, inference failure, duplicate timestamps, frame gaps and
   session resets have distinguishable recorded outcomes.
4. A detector-free replay reproduces the same Covryn track/event outputs for
   the same detection file, commit and configuration.
5. The manifest records model/runtime versions, weight hash, class map,
   thresholds, preprocessing, timestamps, source/rights and file hashes.

### Directional crossing events

1. Declare the counted point, finite line endpoints, direction convention and
   hysteresis band. Require confirmed observed points on both sides of the
   band. A track born beyond the line is not a crossing.
2. A stable side change crossing the finite line emits an event. Re-arm after
   an observed point is established on the opposite side, so a genuine return
   can increment the other direction. Jitter within the band must not count.
3. Declare `max_event_gap_s`. If two observed endpoints imply a crossing over
   an allowed gap, label its time as an inferred interval. Longer gaps remain
   uncertain. Predicted positions alone do not emit events.
4. Every event carries a deterministic ID, source/session/track IDs, rule
   version, direction, source-frame evidence and event time or interval.
   Replaying the same data/configuration produces identical event records.
5. Test stops, reversals, brief occlusion, expiry followed by a new ID and
   reset. Deduplicating a local ID does not solve every physical identity
   switch; report resulting count errors explicitly.

### Report the errors and processing cost

Compare events one-to-one against independently labeled crossings with the
same direction and a declared time tolerance. Report missed crossings, false
crossings, duplicate counts and total counts by direction. Record identity
changes on manually annotated visible intervals and disclose ambiguous or
unscored intervals.

Compare default association, confidence mode and the optional likelihood
metric on the same frozen detections. Change one policy at a time when
isolating its effect; a different retention window can also change results.
Keep losing and difficult clips in the report. Turn every core failure into a
small numeric JSONL reproducer with expected and actual behavior.

Record raw tracker times and sample counts before reporting p50/p95/p99.
Separate decode, detector inference, normalization, tracking and overlay/file
output. Record hardware, build and dropped frames. A fast tracker update does
not establish a fast webcam pipeline.

## Applications after the first counter

| Stage | Application | Reused pieces and additional evidence |
| --- | --- | --- |
| First demonstration | Webcam/public-video tabletop bottle or cup counter | Detector adapter, exact associations and directional events; evaluate against manual crossings. |
| Second application | Zone occupancy and dwell on the same tabletop | Same detection/replay/event interface with one polygon; independently label entry, exit and dwell gaps. |
| Later industrial application | Conveyor flow for suitable packages, components or vials | Reuse the pipeline with a verified target detector and representative permitted footage; evaluate actual conveyor count errors and operating conditions. |

For zone analytics, specify an anchor point such as the box center and use
entry/exit hysteresis. Distinguish observed occupancy from retained estimated
occupancy. A gap proves neither departure nor continued presence; report dwell
coverage and the rule for including uncertain intervals.

Scientific tracking is a later experiment. Sparse particles, beads or droplets
in calibrated public/webcam imagery could use the same replay discipline, but
the current constant-velocity box model requires its own suitability study.
[Trackpy](https://soft-matter.github.io/trackpy/dev/introduction.html) is a useful
scientific baseline with feature finding, coordinate refinement and linking.
Generic boxes do not establish particle-size accuracy, depth, cell lineage or
physical identity through merges/splits.

## Staged milestones and optional evaluation

| Milestone | Reviewable result | Completion condition |
| --- | --- | --- |
| 0: common fixture | Generated detection JSONL, manifest and expected crossings | Both volunteers reproduce the same source-time, coordinate and event rules. |
| 1: recorded clip | Permitted public/webcam clip to detections to Covryn to counts | A documented command works; detector-free replay is available. |
| 2: evidence collection | Planned short clips, manual IDs/events and an error table | Tuning/evaluation split is fixed and hard cases/regressions are reported. |
| 3: live webcam and reuse | Bounded webcam capture, then the zone/dwell example | Drops and resets are visible; both applications share the same input contract. |

Set dates after volunteers state availability. The first sprint needs no RTSP,
MQTT or PLC integration. Those connectors can be considered later after replay
and local event output are reliable. Another contributor, if added, can take
independent labeling or optional integrations without creating another tracker.

An optional later evaluation can use public MOT training annotations and
provided detections; it need not download images or run a new detector. No
benchmark download is required for this first sprint. See [Datasets](DATASETS.md)
for existing MOT17 conventions and terms. Keep tuning/evaluation recordings
separate and retain official ignore/visibility rules.

[TrackEval](https://github.com/JonathonLuiten/TrackEval) provides standard HOTA
and identity metrics for a separate evaluation environment. A pinned
[ByteTrack](https://arxiv.org/abs/2110.06864) or
[OC-SORT](https://arxiv.org/abs/2203.14360) baseline can consume the same frozen
detections. Record versions/configuration and disclose how frame-based
baselines handle timestamp gaps. These are follow-on comparisons, not claims
that standard metrics or competitive results already exist for this demo.

Each PR should contain setup instructions, a small input/output example,
meaningful regressions, source/model/data provenance and limits. Keep detector,
video and evaluation dependencies optional. Model/data licenses are separate
from the repository's [MIT license](../LICENSE). Follow
[Contributing](../CONTRIBUTING.md), and return a minimal replay when behavior
cannot be explained. Reproducible failures give core maintainers evidence for
improving association, occlusion handling and performance.
