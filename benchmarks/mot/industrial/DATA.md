# Reproduce the industrial inputs

Run these commands from the repository root in the benchmark environment.
The reference run used CPython 3.12, OpenCV 4.11.0 and ONNX Runtime
1.23.2 on CPU. Keep the downloads, labels, model and detections local.

## Construction site

Dominic Roberts and Mani Golparvar-Fard (2019),
[Data for: End-to-end visual detection, tracking and activity analysis of
interacting earthmoving equipment](https://doi.org/10.17632/fyw6ps2d2j.1),
Mendeley Data v1, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Credit the authors and identify edits such as overlays when sharing footage.

We took the first 3,000 JPEGs (`I00000` through `I02999`) from each of the
first three folders in archive order. Each frame is 480 × 272. We replayed
at 30 fps because the JPEGs lack capture timestamps. Frames `I00002` and
`I00003` in 152129 are identical and both were kept.

| Folder | Truck IDs in this clip | Labelled truck boxes |
| --- | --- | ---: |
| 104154 | 2 | 2,325 |
| 152129 | 2 | 1,646 |
| 134516 | 2 and 3 | 6,000 |

Only one clip has two labelled trucks. This limits what the test can tell
us about identity switches. The source includes interpolated VATIC polygons.
We use their bounding rectangles and retain the original truck IDs per clip.
An excavator detected as a truck can count as a false positive.

Create `data/` and save `Data.zip` from [version 1](https://data.mendeley.com/datasets/fyw6ps2d2j/1)
there. If you chose Download All, extract `Data.zip` from the outer archive.
The publisher lists SHA-256
`0f93379c917b88ce2874a238ce6a8859c5b465b5a9d73e6c8340240c98d3af9f`.
The original run fetched byte ranges and verified the selected inputs only.
Leave `DetectionTrackingAnnotations.zip` intact. The converter checks its
SHA-256 and the concatenated JPEG bytes in numeric frame order.
[earth.json](earth.json) also pins the converted labels and sequence metadata.

```sh
unzip data/Data.zip 'Data/DetectionTrackingAnnotations.zip' 'Data/video_frames.zip' -d data
unzip data/Data/video_frames.zip 'frames_ce/104154/*' 'frames_ce/152129/*' 'frames_ce/134516/*' -d data/Data
python -m benchmarks.mot.industrial.prepare_earth --data data/Data --root data/earth > data/earth.json
cmp data/earth.json benchmarks/mot/industrial/earth.json
```

## Airport baggage conveyor

Supervisely's [fixed-camera sample](https://github.com/supervisely-ecosystem/conveyor-belt-detection-static-camera)
provides a 1920 × 1080 video at 60 fps with SAM 2.1 and AutoTrack masks.
The publisher invites validation. We could not confirm a redistribution
license for the video and masks. Download directly for local evaluation.
Use separately cleared footage for a public demo.

Download [project.zip from v1.0.0](https://github.com/supervisely-ecosystem/conveyor-belt-detection-static-camera/releases/download/v1.0.0/project.zip)
into `data/`. Check the archive, video and annotation SHA-256 values.

```sh
unzip data/project.zip 'project/ds0/video/conveyor.mp4' 'project/ds0/ann/conveyor.mp4.json' -d data
sha256sum -c <<'HASHES'
2ecdb694db7174ada0571e96a16cd8b3024f20ee2428245e05d7d1a59a1f2772  data/project.zip
875dd48861b86ed7a9d062a46179e279558352c14691e1a9aa1087aafd2d8dc9  data/project/ds0/video/conveyor.mp4
3b735724ac3e71643da7ef81c2a91894ca3958e78d315ec842a820d2587c416b  data/project/ds0/ann/conveyor.mp4.json
HASHES
```

The primary baggage test uses frames 1–1,147 (`bag`, COCO suitcase 28).
An annotation review found an unlabelled suitcase later in the clip.
The cutoff therefore depends on label coverage.
The separate person check uses frames 1–1,582 (`man`, COCO person 0).
Never pool those scores. Both use the same video. The automated masks can
miss objects or drift. Scores measure agreement with those masks.

After predictions are frozen, [conveyor_gt.py](conveyor_gt.py) merges all
mask fragments for each object key per frame and encloses their nonzero
alpha pixels in a box. Each class gets its own integer IDs in source order.
Both datasets use one-based MOT frame numbers and top-left coordinates,
width and height in pixels, and class 1 for each single-class evaluation.

## Generate the shared detections

The [YOLOX-Nano adapter](../../../examples/connectors/yolox.py) checks
the [upstream](https://github.com/Megvii-BaseDetection/YOLOX) 0.1.1rc0 ONNX
export against SHA-256
`c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`.
The extractors use a 0.10 score threshold and read no labels. The truck
class is COCO 7. Each tracker receives the same detections for its class.

```sh
python - <<'PY'
from pathlib import Path
from examples.connectors.nanodet import download_model
from examples.connectors.yolox import YOLOX_URL, YOLOX_SHA
model = Path("benchmark-output/visual/models/yolox_nano.onnx")
if not model.exists():
    download_model(model, YOLOX_URL, YOLOX_SHA)
PY
for clip in earth104154 earth152129 earth134516; do
    python -m benchmarks.mot.industrial.earth "data/earth/$clip"
done
python -m benchmarks.mot.industrial.extract data/project/ds0/video/conveyor.mp4 --classes 28 0
```

Compare the four printed array hashes with the corresponding sequence
`sha256` entries in [frozen.json](frozen.json) before comparing results.
Each extractor also checks its first 120 frames against a fresh run.
Differences in decoding or inference builds may change the arrays.
