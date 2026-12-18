# CPU detection and tracking benchmarks

**Try YOLOX-Nano first for detection.** On the 32 labeled images it achieved
the highest average precision and lowest median latency. The video run had
more variable latency. Test your target footage before picking a model.
See the [connector guide](../../examples/connectors/README.md) for a webcam
demo, annotated frames and detector-free replay.

[Compare motion with optional color](appearance.md) on five synthetic scenes
and the same 120 public video frames. The original measurements below use
the default motion-only tracker.

## Labeled images

| Detector and runtime | AP | AP50 | Precision / recall at 0.35 | Detection p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-Nano · ONNX Runtime | 38.36 | 54.36 | 70.08% / 47.59% | 39.83 / 74.06 |
| NanoDet · ONNX Runtime | 26.67 | 43.09 | 57.35% / 41.71% | 53.01 / 97.04 |
| NanoDet · OpenCV DNN | 26.67 | 43.09 | 57.35% / 41.71% | 123.94 / 225.53 |

[The fixed COCO val2017 subset](DATA.md) has 187 labels across 48 categories,
including 75 people. Results apply only to this sample. COCO box AP averages
IoU thresholds 0.50 through 0.95 in steps of 0.05. AP50 uses 0.50. Both are
shown on a 0–100 scale. Precision and recall pool all classes at IoU 0.50.
At the 0.35 birth threshold YOLOX yielded 89 matches, 38 false positives and
98 misses. NanoDet yielded 78, 58 and 109.

Both adapters use 416 × 416 float32 input, their respective preprocessing,
one class per location, a 0.10 score floor, and same-class suppression above
IoU 0.60. The connector keeps up to 256 survivors per image, highest score
first. A separate count with the same inputs found 85 additional survivors
discarded by each NanoDet backend and zero by YOLOX. The evaluator takes
only the first 100 per image across all categories. These settings limit
recall and differ from full-dataset model evaluations.

## Recorded video

| ONNX Runtime + Covryn | Detect p50 / p95 (ms) | Track p50 / p95 (ms) | Combined frames/s | Detections assigned an ID |
| --- | ---: | ---: | ---: | ---: |
| YOLOX-Nano | 70.16 / 245.18 | 0.32 / 3.33 | 10.15 | 1,317 / 1,507 |
| NanoDet | 71.31 / 129.14 | 0.43 / 2.40 | 12.37 | 1,899 / 8,227 |

The first 120 frames of [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi)
span 0–11.9 seconds at 768 × 576. Covryn uses source timestamps, a 0.35
high score and birth threshold, two hits to confirm, and the
[same tracker configuration](../../examples/connectors/replay.py) for both
models. All surviving candidates enter tracking. Neither run hit capacity.
Both produced confirmed observations on 119 frames. ID assignment includes
births. This footage has no reference IDs here, so these counts cannot
measure identity accuracy. See [motion.md](motion.md) for a separate labeled
pedestrian association check and its data-use restrictions.

## Measurement and raw results

The shared Linux x86-64 host reported an AMD EPYC 7763. Runs used a release
Covryn 0.1.0 wheel, Python 3.12.16, NumPy 2.2.6, OpenCV 4.12.0 and ONNX Runtime
1.23.2 with one CPU thread per backend. Detection covers preprocessing,
inference, decoding and suppression. Tracking includes coordinate scaling,
update and association retrieval. Timings exclude file access, media decoding,
rendering and serialization. Initialization is separate.

- [results.json](results.json) includes image IDs, versions, model hashes and
  sizes, initialization, 96 timings per backend and scores at three cutoffs.
  After four warmups, three passes rotated execution order per image. Only
  the first pass supplied predictions for scoring.
- [video_yolox.json](video_yolox.json) and [video.json](video.json) include
  source and model hashes, tracker settings, initialization, per-frame timings
  and counts. Each run used five warmups with a separate tracker. Throughput
  divides 120 by total measured seconds. Runs were separate and sensitive to
  host load. These are local Python CPU measurements. Browser performance
  requires measurement on the target device.

## Tracking continuity

The [synthetic ID check](occlusion.md) compares the same clean detections
with a previous-frame IoU baseline. Covryn preserved identity after two short
gaps. Both policies switched IDs on the long gap and the difficult crossing.
Run `python -m benchmarks.detection.occlusion` without weights or footage.
An optional [MOT17 research procedure](motion.md) is provided for independent
local evaluation. No real-video identity benchmark is claimed here.

## Reproduce

Run from the repository root in a Python 3.12 environment with Rust available.
The commands fetch the [NanoDet](https://github.com/opencv/opencv_zoo/tree/main/models/object_detection_nanodet)
and [YOLOX-Nano](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0)
checkpoints and public test inputs locally. The scripts verify SHA-256 before
benchmarking. Keep results in `benchmark-output/` to preserve the reference runs.

```bash
python -m pip install . -r examples/connectors/requirements.txt numpy==2.2.6 pycocotools==2.0.10
python benchmarks/detection/download_coco32.py
mkdir -p benchmark-output
curl -fL https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/object_detection_nanodet/object_detection_nanodet_2022nov.onnx -o data/nanodet.onnx
curl -fL https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx -o data/yolox_nano.onnx
curl -fL https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi -o data/vtest.avi

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.detection.benchmark --nanodet data/nanodet.onnx \
  --yolox data/yolox_nano.onnx --output benchmark-output/detectors.json
python -m benchmarks.detection.video --video data/vtest.avi \
  --model data/nanodet.onnx --output benchmark-output/video.json
python -m benchmarks.detection.video --video data/vtest.avi --detector yolox \
  --model data/yolox_nano.onnx --output benchmark-output/video_yolox.json
```
