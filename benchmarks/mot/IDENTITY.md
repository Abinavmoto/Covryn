# Fewer identity switches with the same detector input

[Profiles and settings](../../docs/MULTI_OBJECT_TRACKING.md#video-profile-source-builds) · [MOT17 measurements](shared_motion_results.json) · [MOT20 measurements](dense_results.json)

We tested two opt-in profiles against two targets. Each profile had to
produce fewer total ID switches than standard OC-SORT on its dataset,
and match at least as many pedestrian boxes as the previous Covryn
profile **on every sequence**. Both passed. OC-SORT produced fewer false
positives on both datasets.

These are local TrackEval results on **training videos**. We selected
settings using all seven MOT17 Faster R-CNN sequences and MOT20-01, 02
and 03. We fixed the dense settings before evaluating that profile on
MOT20-05. We already knew the reference results for 05. No hidden test
labels, robot footage or conveyor counts were evaluated.

## Scored detections on MOT17

Shared motion estimates a common translation from provisional matches
and repeats assignment with shifted predictions. It uses only current
and earlier detections. On 67,639 public Faster R-CNN detections over
5,316 frames, it matched **334 more boxes** than the earlier video
profile with **139 fewer ID switches** and 20 more false positives.

| Tracker | ID switches ↓ | Recall ↑ | Switches / 1k matches ↓ | HOTA ↑ | IDF1 ↑ | MOTA ↑ | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn video | 581 | 51.39% | 10.07 | 48.20 | 56.35 | 49.37 | 57,715 | 1,698 | 54,582 |
| Covryn shared motion | 442 | 51.69% | 7.61 | 49.72 | 58.24 | 49.77 | 58,049 | 1,718 | 54,248 |
| ByteTrack | 625 | 51.43% | 10.82 | 47.42 | 55.28 | 49.42 | 57,751 | 1,624 | 54,546 |
| OC-SORT | 463 | 49.25% | 8.37 | 46.97 | 54.40 | 48.06 | 55,310 | 879 | 56,987 |

| Sequence | Video switches | Shared motion switches | OC-SORT switches | Extra matches vs video |
| --- | ---: | ---: | ---: | ---: |
| 02 | 45 | 49 | 44 | +27 |
| 04 | 34 | 34 | 43 | +24 |
| 05 | 44 | 34 | 27 | +12 |
| 09 | 18 | 17 | 18 | +2 |
| 10 | 211 | 137 | 163 | +138 |
| 11 | 40 | 30 | 34 | +42 |
| 13 | 189 | 141 | 134 | +89 |

Most of the reduction came from sequences 10 and 13. Switches increased
on 02. The 21-switch advantage over OC-SORT is small and comes with 839
additional false positives. The new profile changes the birth threshold,
overlap floor and motion noise as well as the translation estimate. In
an intermediate run with just the shift and the lower overlap floor,
we saw 456 switches and 57,940 matches, with one fewer match on 09.

Objects travelling together can bias the translation estimate. For
example, identical movement along a conveyor can look like camera motion.
Do not interpret these residual pixel velocities as robot-frame velocities.

**Alternate detector check.** We kept the settings fixed and repeated
05, 09 and 11 with [SDP detections](shared_motion_sdp_results.json).
Shared motion recorded 163 switches, 380 false positives and 7,070 misses.
The earlier video profile recorded 234, 416 and 7,178 respectively.
OC-SORT recorded 180, 256 and 8,356. These are the same scenes with
different detections, so we excluded them from the Faster R-CNN totals.

## Equal-weight detections on MOT20

The [binary score comparison](ROBUSTNESS.md) explains why all four
trackers receive the same 661,143 boxes over 8,931 frames with equal
weight. Dense tracking lets a retained ID compete directly with an
active neighbor. It smooths velocity and charges a small cost for an
old prediction. Relative to the earlier equal-weight profile, this
recovered **2,090 matches**, with **5,177 fewer ID switches** and 133
fewer false positives.

| Tracker | ID switches ↓ | Recall ↑ | Switches / 1k matches ↓ | HOTA ↑ | IDF1 ↑ | MOTA ↑ | TP | FP | FN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn equal weight | 8,835 | 52.64% | 14.79 | 37.66 | 42.42 | 51.45 | 597,269 | 4,675 | 537,345 |
| Covryn dense | 3,658 | 52.82% | 6.10 | 44.28 | 53.72 | 52.10 | 599,359 | 4,542 | 535,255 |
| ByteTrack | 5,995 | 52.44% | 10.08 | 40.56 | 47.60 | 51.28 | 594,953 | 7,162 | 539,661 |
| OC-SORT | 4,541 | 47.11% | 8.49 | 40.61 | 47.96 | 46.50 | 534,560 | 2,426 | 600,054 |

| Sequence | Equal-weight switches | Dense switches | OC-SORT switches | Extra matches vs equal weight |
| --- | ---: | ---: | ---: | ---: |
| 01 | 114 | 83 | 77 | +6 |
| 02 | 762 | 517 | 496 | +31 |
| 03 | 2,571 | 1,082 | 1,489 | +926 |
| 05 | 5,388 | 1,976 | 2,479 | +1,127 |

OC-SORT switched less often on 01 and 02. On 05 the dense profile
matched 341,286 boxes against 302,367 for OC-SORT, while producing
1,889 false positives against 834. The profile expects fairly smooth
motion. In the synthetic [continuity checks](../detection/continuity.py)
it switched twice at an ambiguous crossing and four times in the
accelerating pair. Validate the profile on the intended camera.

## Reproduce both comparisons

Use the [source build and dataset instructions](VIDEO.md#reproduce-from-the-source-tree)
through extraction and the thread settings. The v0.1.0 wheels predate
these options. Run from the repository root.

```sh
python -m unittest benchmarks.mot.test_shared_motion benchmarks.mot.test_dense
python -m benchmarks.mot.shared_motion --check
python -m benchmarks.mot.shared_motion --alternate --check
python -m benchmarks.mot.dense --check
diff -u benchmarks/mot/shared_motion_results.json benchmark-output/shared_motion/shared_motion_results.json
diff -u benchmarks/mot/shared_motion_sdp_results.json benchmark-output/shared_motion/shared_motion_sdp_results.json
diff -u benchmarks/mot/dense_results.json benchmark-output/dense/dense_results.json
```

Both runners verify file hashes and frame counts against the archived
[MOT17 scored](video_results.json) and [MOT20 equal-weight](robustness_results.json)
runs. Those reports contain the pinned reference scores and output hashes.
Recreate the reference trajectories with the [video](VIDEO.md#reproduce-from-the-source-tree)
and [equal-weight](ROBUSTNESS.md#reproduce) runners. Input coordinates and
row order are fixed. Each tracker keeps its own confirmation rules.
Covryn outputs filtered boxes only for confirmed tracks observed in the
current frame. No predictions, interpolation, images or future frames
supply missing detections. Labels enter only during evaluation.

TrackEval pools the sequence statistics. HOTA, IDF1 and MOTA use a
100-point scale. Recall is TP / (TP + FN) using CLEAR matches at IoU 0.5.
The switch rate is 1,000 × IDSW / TP. Each `--check` compares integer
counts before rounding. A decrease in recall on any video or a tie or
loss on total switches fails the check after writing the report.
