# Testing detection and tracking

Use the [browser demo](https://abinavmoto.github.io/Covryn/) or the
[Python connectors](../examples/connectors/) to compare detectors, replay
detections and check how often a cup crosses a line. Choose either task
below. The [directional counter](../examples/connectors/COUNTING.md) also
runs on synthetic input without a camera, video decoder or model weights.

## First demonstration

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

## Independent tasks

### 1. Validate the connector and measure processing delay

Use the [Python connector](../examples/connectors/README.md) to record and
replay the same test clips with both pretrained detectors. Begin with the
webcam on one stationary cup. Check frame timestamps, class IDs and overlay
alignment on landscape and portrait input. Save source details, hashes,
manifests, detection logs and a short report of missed and duplicate boxes.
Use the same clips for both models. From the repository root, replay one
run and compare its track rows byte for byte on the same build.

```sh
python -m examples.connectors.replay runs/clip/detections.jsonl > replay.jsonl
cmp runs/clip/tracks.jsonl replay.jsonl
```

Measure the capture-to-result delay and the detector and tracker timings
separately on the intended laptop. Try one change at a time, such as bounding
the camera queue or sampling fewer frames. Compare latency, dropped frames,
ID switches and counts on held-out clips before recommending a faster mode.
The browser processes available frames, so use Python for frame-by-frame
comparisons. Retain the frozen detection logs for the event evaluation.

### 2. Replay crossings and measure counting errors

From the repository root with Covryn installed, run the built-in example.

```sh
python -m examples.connectors.count --demo
```

The synthetic cup crosses from left to right between frames 2 and 5,
then right to left between frames 8 and 11. Expect two event records on
standard output and a summary of 13 frames on standard error.

For a recorded test, save one complete browser export as `detections.jsonl`
or use a Python connector detection log. Class 41 means cup in the bundled
detectors' zero-based class map. Check the map before using another model.

```sh
python -m examples.connectors.count detections.jsonl --class-id 41 > events.jsonl
```

Read the [counter guide](../examples/connectors/COUNTING.md) for its line,
hysteresis and gap rules. Compare confirmed observations with the events
in `events.jsonl`. Predictions alone must never trigger a count.

Independently label object identities and crossings in the test clips.
Record misses, false counts, duplicate counts and identity changes. Replay the
same detections with a fixed configuration before evaluating a change.
Deliver `events.jsonl`, a count/error table, annotations, configuration and
one command to reproduce the result.
A follow-up task is to reuse this interface to measure zone occupancy and dwell.

The tracker supports optional
`association_metric="gaussian_likelihood"` and exact input-to-track association
records. The default remains `"mahalanobis"`. Record the installed commit and
follow its API guide. The optional policy still needs real-recording evaluation.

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
training and evaluation evidence. Record SHA-256 hashes of the frozen clips
and detection files so comparisons use identical inputs.

For each clip record its webcam origin or public URL, retrieval/recording date,
source and rights information, video hash and detection-file hash. Keep a small
manual label file with visible object IDs, annotated frame/time ranges,
crossing direction and time or interval, and ambiguous/occluded intervals.
Choose a counting rule before annotation. Do not derive the expected crossings
from the tracker output being tested.

These small manual labels support event error and annotated identity-continuity
reports. HOTA/IDF1 additionally require the evaluator's appropriate complete
annotations and rules; do not label a sparse manual diagnostic as those metrics.

## Connector contract for DetectionFrame v1

Write one line per successfully processed frame. Each line is a JSON object
containing all detections for that frame.
The [connector replay](../examples/connectors/replay.py) validates the
envelope and accepts one stream, session and frame size per file. It
recomputes associations from detections even when the browser export
contains its own assignments. The [generic tracking example](../examples/multi_object_tracking.py)
reads only the `timestamp_s` and `detections` payload and uses different
tracker settings.

Here is the first record of a session, expanded for readability.

```json
{
  "schema_version": "covryn.detection-frame.v1",
  "stream_id": "tabletop-webcam-01",
  "session_id": "recording-20261215-a",
  "frame_id": 0,
  "timestamp_s": 0.0,
  "frame_size": [1280, 720],
  "detections": [
    {
      "bbox": [260.0, 180.0, 304.0, 238.0],
      "confidence": 0.82,
      "class_id": 41
    }
  ]
}
```

| Field | Connector rule |
| --- | --- |
| `schema_version` | Exact supported version string. |
| `stream_id` | Nonempty identifier for the video/webcam coordinate stream. |
| `session_id` | Nonempty identifier changed on reset or a change to the time/coordinate convention. |
| `frame_id` | Contiguous integer index of processed frames starting at 0. Keep capture drops in a separate log. |
| `timestamp_s` | Finite, nonnegative source time in seconds, strictly increasing within a session. Record its origin and clock convention. |
| `frame_size` | Positive integer `[width, height]` of the image used for box coordinates. |
| `detections` | List in original input order. Use `[]` for successful inference with no detections. |
| `bbox` | Finite `[left, top, right, bottom]` within image bounds in source pixels, with positive width and height. |
| `confidence` | Required finite score in `[0, 1]`. Preserve its detector-defined meaning. It is not automatically a probability or a measurement variance. |
| `class_id` | Required field with an unsigned 32-bit integer or `null`, interpreted through the fixed manifest class map. |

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
  skipped frames and failed inference belong in separate diagnostics. Inspect
  the connector manifest for the stop reason. Preserve actual source times
  across any skipped input frames.
- Use one tracker per `(stream_id, session_id)`. Namespace local IDs with both
  values because numeric IDs repeat across streams and after reset.
- Validation, capacity and numerical errors leave a frame uncommitted. Record
  the error. The connector stops the run on failure. Never publish the previous
  snapshot as a fresh result.

### Preserve the actual association

`tracker.associations()` returns a tuple of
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
2. Count each track ID at most once per direction per session. A return
   can increment the opposite direction. Repeated trips in the same direction
   with the same ID and jitter inside the band generate no further events.
3. Declare `max_event_gap_s`. If two observed endpoints imply a crossing over
   an allowed gap, label its time as an inferred interval. Longer gaps remain
   uncertain. Predicted positions alone do not emit events.
4. Every event carries a deterministic ID, stream/session/track IDs, schema
   version, rule settings, direction, frame evidence and an inferred interval.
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
| 0: common fixture | Generated detection JSONL, manifest and expected crossings | Repeated runs with identical settings reproduce the same crossing events. |
| 1: recorded clip | Permitted public/webcam clip to detections to Covryn to counts | A documented command works; detector-free replay is available. |
| 2: evidence collection | Planned short clips, manual IDs/events and an error table | Tuning/evaluation split is fixed and hard cases/regressions are reported. |
| 3: live webcam and reuse | Bounded webcam capture, then the zone/dwell example | Drops and resets are visible; both applications share the same input contract. |

The first demonstration needs only local input and event output. Evaluate
RTSP, MQTT or PLC integration separately once replay and counting are reliable.

An optional later evaluation can use public MOT training annotations and
provided detections; it need not download images or run a new detector. No
benchmark download is required for the counter demo. See [Datasets](DATASETS.md)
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
