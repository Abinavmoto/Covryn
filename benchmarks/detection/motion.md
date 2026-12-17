# Exploratory pedestrian association check

This optional local test asks how often two association policies assign
different track IDs to successive detections of the same labeled pedestrian.
It uses the first 100 frames of the MOT17-09-DPM training sequence (about
3.3 seconds). This is too short to establish tracker accuracy. The counts use
the matching rules below and are unsuitable for comparisons with official
MOTChallenge leaderboard scores.

## Local inputs

[MOTChallenge](https://motchallenge.net/data/MOT17/) publishes MOT17 under
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).
Use this check only for non-commercial research under those terms. Credit
MOTChallenge and the [MOTChallenge benchmark authors](https://arxiv.org/abs/2010.07548).
Keep frames, annotations, detections and tracks local. The script downloads
nothing and writes only aggregate measurements to the ignored
`benchmark-output/` directory by default.

With the Covryn wheel and [connector dependencies](../../examples/connectors/requirements.txt)
installed, provide the [YOLOX-Nano checkpoint](https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_nano.onnx)
and a local copy of `MOT17/train/MOT17-09-DPM`. The script checks the model
and original `gt/gt.txt` hashes and requires every JPEG from
`img1/000001.jpg` through `img1/000100.jpg`. Run from the repository root.

```bash
python -m benchmarks.detection.motion \
  --sequence data/MOT17/train/MOT17-09-DPM \
  --yolox data/yolox_nano.onnx
```

## Protocol

- Run YOLOX-Nano once per frame. Both methods receive the same COCO person
  detections at confidence ≥ 0.35, in the same order.
- The baseline reuses IDs from the preceding frame by greedily taking
  one-to-one pairs in decreasing order of intersection over union (IoU),
  down to 0.50 inclusive. Unmatched detections receive fresh IDs. An empty
  frame ends all baseline tracks.
- Covryn uses the [connector settings](../../examples/connectors/replay.py)
  at 30 fps. Use each detection's exact index in `tracker.associations()`,
  including new tracks. Evaluate raw boxes and omit prediction-only output.
  The score cutoff excludes the connector's weak-detection recovery stage.
- For scoring only, convert one-based MOT box origins to zero-based pixels.
  Match raw detections to active class-1 labels with the same greedy IoU
  rule. Break ties by detection index then label file order. Ignore remaining
  detections paired with distractor classes 2, 7, 8 or 12 under the same rule.
  Neither tracker receives ground truth.
- Count a **switch** when two successive matches for the same labeled
  pedestrian have different assigned IDs, even across missed frames.
  `people_with_multiple_ids` counts pedestrians receiving more than one
  ID. `ids_shared_by_people` counts assigned IDs matched to multiple people.
  Always read these with the matched and missed counts. A missed person
  cannot contribute a switch until matched twice.
