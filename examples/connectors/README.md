# Local object detection and tracking

Run a CPU detector on an image, a recorded video or a webcam. Covryn associates
the boxes and reports which input rows it used. All input stays on the machine.
The two optional packages add video decoding, image transforms and DNN inference
(OpenCV), plus a second CPU inference backend (ONNX Runtime). The detector
stack and checkpoints are separate from the Covryn wheel.

Try the [directional counter](COUNTING.md) to turn a detection log into
left-to-right and right-to-left events. Run a synthetic round trip without
a camera or weights using `python -m examples.connectors.count --demo`.

## Run

From the repository root, use a Python 3.12 virtual environment and the Rust
toolchain to build the local package, or install a matching prebuilt wheel.
Use a **new output directory** for each run.

```sh
python -m pip install .
python -m pip install -r examples/connectors/requirements.txt
python -m unittest discover -s tests -p test_nanodet_connector.py
python -m examples.connectors.detect --download-model --detector yolox \
  --video clip.mp4 --max-frames 120 --output-dir runs/clip --annotate \
  --source-note "Own tabletop recording, internal testing"
python -m examples.connectors.detect --download-model --detector yolox \
  --webcam 0 --max-frames 150 --output-dir runs/camera
python -m examples.connectors.detect --download-model --image frame.jpg \
  --output-dir runs/still --annotate
```

The tests generate their own inputs. They need no camera, media files, network
or model. For a public video example and recorded measurements see
[the detection benchmarks](../../benchmarks/detection/README.md).

Only `--download-model` permits fetching missing weights. Files go under
`~/.cache/covryn/` by default. Pass `--model path/to/model.onnx` for an
explicit location. Every load checks the model SHA-256. With no download flag
the CLI works offline. Choose a model and runtime as follows.

| Detector | Runtime | Checkpoint and upstream license |
| --- | --- | --- |
| `--detector nanodet` (default) | `--backend onnxruntime` (default) or `--backend opencv` | [OpenCV Zoo NanoDet-Plus m 1.5x 416, November 2022](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet), Apache-2.0 |
| `--detector yolox` | `--backend onnxruntime` | [YOLOX-Nano 0.1.1rc0](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0), [Apache-2.0](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE) |

## Optional color samples

Add `--appearance` to the video or webcam command to try a color cue.
It works with either detector. Try a pair of differently colored cups,
then repeat with matching cups. Motion remains the default.

Each enabled detection gets an optional `appearance_rgb` field. This is an
array of three integer RGB bytes or `null` for an unavailable sample.
The manifest identifies the sampler as `median_rgb_9x9_v1`. Replay and
directional counting read the samples from the JSONL automatically.
Use a build with RGB support. Older builds may ignore the extra field.
Remove the field from all detections to rerun motion alone on identical boxes.

The [crossing experiment](../../benchmarks/detection/appearance.md)
shows how a misleading sample can cause an ID change. Check individual
events against footage before using these counts.

## Inspect and replay

- `detections.jsonl` carries one [DetectionFrame v1](../../docs/CONTRIBUTOR_TRACKING_TASKS.md)
  record per successful frame. Each row has a source pixel box
  `[left, top, right, bottom]`, confidence and zero-based class index. The
  manifest lists all 80 classes. Bottle is 39 and cup is 41.
- `tracks.jsonl` reports source pixel states, pixel/second velocities, and
  Covryn's exact `associations`. Match each association's `detection_index` to
  the same frame's detection list. Use `(stream_id, session_id, track_id)` for
  identity. For a counter use confirmed, observed states only. Predictions
  have no link. A single image can yield tentative births only.
- `--annotate` additionally saves one JPEG per frame. Yellow shows births and
  green shows other associations. The score belongs to the detection.
  Unassigned candidates remain in the JSONL.
- `manifest.json` records timestamps, source details, runtime versions, hashes,
  preprocessing, tracker settings, capacity drops and stop reason. Include
  origin, date and permissions with `--source-note` before sharing a recording.
  Confirm that sharing any footage or annotated images is permitted.

Replay uses only Covryn and its NumPy dependency. On the same build, the
following commands reproduce track rows from this connector's detection file.

```sh
python -m examples.connectors.replay runs/clip/detections.jsonl > replay.jsonl
cmp runs/clip/tracks.jsonl replay.jsonl
```

The generic `examples/multi_object_tracking.py` also reads the payload. It
uses different settings. Use the connector replay for exact comparisons.

## Geometry, thresholds and timing

Both adapters accept uint8 BGR images and resize the longest side to 416
with linear interpolation. The short side rounds down to at least one pixel.
NanoDet centers the RGB image on black, normalizes with the manifest mean
and standard deviation, then decodes four discrete distributions per anchor.
YOLOX uses unnormalized BGR, pads the right and bottom with 114, and multiplies
objectness by the highest class score. Both undo padding and per-axis scaling,
clip to image bounds and discard zero-area boxes.

Each location contributes its strongest class at scores of at least 0.10.
Greedy suppression removes same-class boxes above IoU 0.60. Keep the highest
256 survivors with stable ties in anchor order. The CLI records the number
of additional survivors as `capacity_drops`. For the programmatic
`detector.detect(image_bgr, stats=counts)` API, pass an empty dictionary
to accumulate that count when truncation occurs.

Tracking uses a uniform scale of `416 / max(width, height)` without padding.
The two-stage policy allows a birth at 0.35, confirms after two hits and can
associate weaker observations down to 0.10. Coordinates returned by the
low-level `track` helper are in these scaled units. The CLI and replay return
source coordinates. See [replay.py](replay.py) for all settings.

File inputs use OpenCV presentation times in seconds. Inspect timestamps for
your decoder. For known constant-rate video only, `--fps 30` uses frame index
divided by 30. Webcam capture defaults to 300 reads. It uses a monotonic clock
immediately after each read, requests a one-frame driver buffer and processes
one image at a time. Driver latency and driver-side drops are unknown. IDs
count successful source reads. Maximum processing delay excludes capture.

Each run starts a new session. A successful empty result emits `[]`. Invalid
timestamps, frame gaps in a replay, dimension changes, failed inference and
unexpected read errors stop the session. The run manifest records errors
separately from successful rows. If the decoder reports no total frame count,
OpenCV cannot distinguish EOF from a failed read. The stop reason then reads
`end_or_decode_error`. An inaccurate reported frame count can also cause an
early-end error. Check the manifest and hashes before consuming a run.
