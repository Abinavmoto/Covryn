# Datasets and evaluation

FliterRs evaluates sequences of numeric measurements. A linear Kalman filter does not require a training dataset; it requires a state model, initial uncertainty, and process/measurement noise covariances. Real data is useful for calibrating those parameters, checking estimation quality, and measuring application performance.

The library accepts NumPy arrays and measurement sequences. Its optional tracker accepts unassociated boxes and performs motion-based association. Dataset loading and timestamp alignment remain application responsibilities. See the [compatibility contract](COMPATIBILITY.md) for supported shapes and models.

## Choose an input path

| Input | Entry point | Reference example |
| --- | --- | --- |
| Unordered detector boxes per frame | `MultiObjectTracker` | [JSONL detections and persistent IDs](MULTI_OBJECT_TRACKING.md) |
| One already-associated position stream | `StreamingKalmanFilter` | [Timestamped CSV motion estimation](TRACKING.md) |
| One timestamped sensor channel | `StreamingKalmanFilter` | [Pressure estimation and response delay](IIOT.md) |

The introductory examples use deterministic synthetic observations and need no downloaded dataset or model. The separate [SKAB evaluation](IIOT_SKAB.md) downloads a pinned real sensor archive and retains its external license. Real-scene tracking quality remains a separate evaluation requirement. Keep evaluation references separate from tracker and filter inputs.

## Input schema

Use one chronological stream per object or sensor channel. The following CSV/Parquet schema is a preprocessing convention, not a built-in file loader.

| Field | Requirement | Meaning |
| --- | --- | --- |
| `sequence_id` | Required | Recording identifier. Reset filter state between independent recordings. |
| `track_id` | Required for multiple objects/channels | Stable identity within the recording. Keep each `(sequence_id, track_id)` in a separate filter. |
| `timestamp_s` | Required | Finite timestamp in seconds, strictly increasing within a stream. |
| `measurement_x` | Required when valid | First observed coordinate or scalar sensor value. |
| `measurement_y` | Required for valid 2D observations | Second observed coordinate, in the same coordinate frame as the reference. Omit for scalar signals. |
| `measurement_valid` | Required | Boolean indicating whether the whole measurement vector is available. |
| `reference_x`, `reference_y` | Optional | Independently measured or annotated reference values for accuracy scoring. Keep separate from filter inputs. |
| `reference_valid` | Required when references contain gaps | Boolean controlling which reference samples can be scored. |
| `frame_index`, `detector_score`, `visibility` | Optional | Source identifiers and quality metadata retained for reproducibility and stratified reporting. |

Record coordinate units and frame conventions alongside the file: for example, pixels in an image or degrees Celsius from a calibrated sensor. Measurements and references must use compatible units and timestamps.

Convert a valid 2D row to `[measurement_x, measurement_y]` and an invalid row to Python `None`. `None` skips the whole observation; NaN/Inf and selectively missing coordinates are unsupported. Preserve missing time steps rather than removing their rows.

For a constant-velocity batch model, timestamps must follow a uniform grid and `F/Q/H/R` remain fixed within the call. For irregular sampling, compute the elapsed time and use `StreamingKalmanFilter.set_process_model(F, Q)` before prediction, or individual `predict(F=..., Q=...)` calls on the mutable facade. Such trajectories are outside the current fixed-model RTS smoother contract.

## Public example: MOT17 detections

The [official MOT17 archive](https://motchallenge.net/data/MOT17/) provides [MOT17Labels.zip](https://motchallenge.net/data/MOT17Labels.zip), listed as 9.7 MB. It contains detector outputs, sequence metadata, and training annotations without images. A first integration can use `train/MOT17-02-FRCNN`: 600 frames at 30 Hz. The numerical replay does not require downloading video or running a detector.

The archive contains these inputs:

| File | Use |
| --- | --- |
| `seqinfo.ini` | Read `frameRate` and `seqLength`; derive `timestamp_s = (frame_index - 1) / frameRate`. |
| `det/det.txt` | Read the first seven fields: frame, placeholder ID, left, top, width, height, score. The placeholder ID is not an object identity. |
| `gt/gt.txt` | Training annotations: frame, object ID, left, top, width, height, mark, class, visibility. |

Convert boxes to centers using `x = left + width / 2` and `y = top + height / 2`, retaining the dataset's pixel convention. Sort by frame explicitly. Annotation parsing and pedestrian/ignore semantics are documented in [TrackEval's MOTChallenge reader](https://github.com/JonathonLuiten/TrackEval/blob/master/trackeval/datasets/mot_challenge_2d_box.py). For a pedestrian component experiment, eligible reference rows have class `1` and a nonzero mark; retain visibility for reporting.

MOT17 has DPM, Faster R-CNN, and SDP versions of the same videos. Use one detector variant consistently and split calibration/evaluation by underlying video, not by detector suffix.

**Access and license:** the dataset is CC BY-NC-SA 3.0, with possible additional source conditions. Its terms apply independently of this library's MIT license; commercial use requires appropriate permission. The official benchmark's submission/evaluation service is closed. Local replay remains possible. Follow the [official archive's current terms](https://motchallenge.net/data/MOT17/) and do not bundle dataset files into library distributions.

Reference archive SHA-256: `0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9`.

### Isolate filtering from association

Detections arrive without persistent identities. Never feed every detection in a frame into one filter or concatenate different people into a trajectory.

For a filter-only experiment, construct fixed per-object streams before timing either library. One option is deterministic, one-to-one matching between detections and eligible annotated boxes using intersection-over-union and a declared threshold. Exclude unresolved matches, insert `None` for unmatched steps within a track, and report matched, unmatched, and excluded counts. Freeze the resulting streams for both implementations.

Label this **ground-truth-assisted association**. It measures filtering conditional on that association and does not establish complete tracking performance. Association errors, false positives, track births/deaths, and identity switches require a separate tracker evaluation. Do not report MOTA/IDF1 from a component replay as if it were a full tracker.

Do not use annotated centers as both observations and scoring references. Adding artificial noise to annotations is a useful controlled experiment, but it must be reported as synthetic measurements on real trajectories.

## Model and evaluation protocol

For 2D centers, a useful initial model has state `[x, vx, y, vy]`, measurement `[x, y]`, a constant-velocity transition with `dt = 1 / frameRate`, and an observation matrix selecting the two position coordinates. Pixel motion need not be exactly constant velocity; the model's adequacy is part of the evaluation.

1. **Define the split and parameters.** Select separate calibration and evaluation recordings. Estimate `R` from calibration measurement/reference residuals; tune `Q` on calibration/validation data. Record `F`, `H`, `Q`, `R`, initial `x/P`, initialization time, and update order. Do not tune on evaluation references or initialize from future ground truth.
2. **Check numerical agreement.** Run released FilterPy 1.4.5 and FliterRs on identical observations, missing masks, initial states, and matrices. Compare all four batch outputs with declared absolute/relative tolerances. Report maximum differences and numerical failures. Matching the reference implementation and matching the physical reference are separate checks.
3. **Measure estimation quality.** Report position RMSE/MAE against valid annotated references, sample coverage, and error during missed detections. Include the raw detector error on the same matched observations. Report causal filtering and offline RTS smoothing separately: smoothing uses future observations and currently requires fixed `F/Q`, `alpha=1`, and no controls.
4. **Measure runtime.** Preserve real track lengths and independent filter initialization. Report warmed repeated timings, median latency/throughput, hardware, versions, and batch sizes. Include Python/native conversion and output construction in library timing. Report loading/association time separately, and add complete replay timing when evaluating the application. A filter-only gain is not a camera-pipeline gain.

A small trajectory is sufficient to check integration. An aggregate **10,000–100,000 observations across multiple tracks** is a practical initial performance workload, not a universal statistical minimum. Retain representative missing observations, motion changes, and short trajectories instead of manufacturing one long uninterrupted track. Record the archive hash, selected recordings, preprocessing settings, retained counts, and model parameters with the results.

## Industrial sensor recordings

The implemented [SKAB replay](IIOT_SKAB.md) provides a small Kaggle-based starting
point: an archive-hash-verified loader, separate normal calibration/validation and
evaluation segments, recorded timestamp gaps, per-observation audit output and
raw timing samples. It explicitly handles overlapping recordings and conflicting
annotations. Its prediction targets are recorded values; its separate stress
experiment adds declared artificial corruption to a real recording.

Temperature, pressure, flow, or encoder logs can use the same schema with a scalar value or a small measurement vector. Record timestamps, units, device/run identifiers, validity flags, and operating transitions. A synchronized independent reference is needed to quantify physical estimation error; without one, report numerical agreement and runtime without claiming improved physical accuracy. Compare a level or level-and-drift model only where that approximation suits the process.

Raw camera/IMU pose fusion generally requires orientation and nonlinear observation models. It is outside the current linear-filter subset unless the application first supplies appropriately linearized measurements; EKF/UKF functionality is not implemented.
