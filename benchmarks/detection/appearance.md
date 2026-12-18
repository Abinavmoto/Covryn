# Does color help when two objects cross?

[Run the comparison](https://abinavmoto.github.io/Covryn/crossing.html) · [Try a video](https://abinavmoto.github.io/Covryn/?color=1) · [Tracking rule](../../docs/MULTI_OBJECT_TRACKING.md#optional-rgb-observations)

A detector can return every box and still leave the path of each object
ambiguous. At frame 9 the centers are at 198 and 218 pixels. One tenth of a
second later they are at 200 and 216. Did the objects cross or turn around?

## Five controlled cases

All cases reuse the [original crossing](occlusion.md) observations, sorted
by horizontal position. Each method assigns 40 of 40 perfect detections
across 20 frames at 10 fps. A switch is a change in assigned ID between
successive observations of a reference object. Lower is better.

| Ground truth and available evidence | Motion switches | Motion + color switches |
| --- | ---: | ---: |
| Cross with different stable colors | 2 | 0 |
| Turn back with different stable colors | 0 | 0 |
| Cross with identical colors | 2 | 2 |
| Cross with color samples withheld | 2 | 2 |
| Turn back as the two colors swap | 0 | 2 |

Every switch occurred at frame 10. In the first and last cases the tracker
receives identical boxes and sampled colors but the reference identities
follow opposite paths. Color helps only when it carries reliable identity
information. These deliberately constructed controls cannot estimate
accuracy on new video.

The [fixture](appearance.py) draws overlapping cobalt and light rectangles
on a 416 × 416 image. Both methods receive the same boxes, class and score.
Reference letters are reserved for scoring. The [sampler](../../examples/connectors/appearance.py)
measures a 9 × 9 grid inside each clipped box, taking integer pixel positions
at tenths of each extent. It excludes pixels inside another detection with
confidence ≥ 0.35. Boxes under 10 pixels on either axis or with fewer than
nine usable samples get no color. Otherwise each channel is the median
of visible samples, rounded down. Only the three bytes are passed to Covryn.

## What changed on real footage?

The [recorded run](appearance_video.json) replays 1,507 YOLOX-Nano
detections from the first 120 frames of [OpenCV vtest.avi](https://github.com/opencv/opencv/blob/master/samples/data/vtest.avi).
The two methods receive the same candidates. The optional sampler returned
1,181 usable triples. This clip has no reference IDs or verified crossings
in this experiment.

| Measurement | Motion | Motion + color |
| --- | ---: | ---: |
| Detections assigned an ID | 1,317 | 1,330 |
| Distinct IDs | 17 | 18 |
| Left to right / right to left | 2 / 2 | 2 / 2 |
| Median sampling and tracking time per frame | 0.095 ms | 0.534 ms |
| 95th percentile | 0.183 ms | 0.910 ms |

**The totals agree, but only two events match exactly.** The same
direction and starting and ending detections were found for frames 59–60
and 102–105. Motion alone also counted 56–61 and 61–62. Color instead
counted 19–24 and 73–76. For 37 of the 1,308 detections assigned in both
runs, the preceding detection in that trajectory changed. This comparison
ignores arbitrary ID numbering. It establishes a behavioral difference,
with no basis for ranking the two methods by accuracy.

## Reproduce

Install the [local package and optional connector dependencies](../../examples/connectors/README.md).
The synthetic controls need only the wheel and NumPy. The video test also
requires the pinned public inputs from the [video benchmark](README.md).
Run from the repository root.

```sh
python -m benchmarks.detection.appearance
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.detection.appearance_video \
  --video data/vtest.avi --model data/yolox_nano.onnx
```

For timing, use one warm pass, then ten alternating passes per mode with
fresh trackers. Pool per-frame elapsed times. This includes Python row
conversion and, when enabled, color sampling. Exclude detection, decoding,
counting and serialization. Median paired overhead was 0.433 ms per frame
on this shared Linux CPU host. Timings vary and do not predict browser
performance. The JSON contains input hashes and runtime versions. Each
crossing array records direction, start frame, start detection index,
end frame and end detection index.
