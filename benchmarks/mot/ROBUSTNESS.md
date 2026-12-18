# When to trust a detection score or a motion prediction

[Usage](../../docs/MULTI_OBJECT_TRACKING.md#video-profile-source-builds) · [Scores and hashes](robustness_results.json) · [Runner](robustness.py) · [Earlier video profile](VIDEO.md)

**Keep the scored video profile for a detector that provides meaningful
confidence values.** Try `unscored=True` when the candidates have already
been selected and the supplied numbers cannot rank them. Test
`observation_recovery=True` separately if parts can stop behind a guard.
Both options are off by default.

For a follow-up on the same equal-weight inputs, see
[dense tracking on MOT20](IDENTITY.md). That comparison retains these
results as the baseline.

## MOT20 with binary detection scores

The four training files in the [MOT20 archive](https://motchallenge.net/data/MOT20/)
contain 661,143 detections. Their row counts match Table 3 of the
[MOT20 paper](https://arxiv.org/abs/2003.09003). Column seven is 0 on
613,447 rows and 1 on the rest. The original thresholds excluded every
zero, leaving 2,421 of 8,931 frames without a candidate. We have no basis
for assigning a fractional confidence to those rows.

The scored run below preserves that behavior for comparison. The other
three runs give every supplied box equal weight. Covryn disables the score
cutoffs and score multiplier internally, keeping original values for audit.
The pinned [reference adapters](baselines.py) receive a private copy with
every score set to one. Coordinates, frame order and row order are identical.
Each tracker keeps its own confirmation and retention rules. No images,
annotations or future frames enter the association step.

| Tracker | HOTA | MOTA | IDF1 | Precision | Recall | Switches / 1k |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn, scored | 10.69 | 3.58 | 5.66 | 99.99 | 3.60 | 6.02 |
| Covryn, equal weight | 37.66 | 51.45 | 42.42 | 99.22 | 52.64 | 14.79 |
| ByteTrack, equal weight | 40.56 | 51.28 | 47.60 | 98.81 | 52.44 | 10.08 |
| OC-SORT, equal weight | 40.61 | 46.50 | 47.96 | 99.55 | 47.11 | 8.49 |

HOTA, MOTA, IDF1, precision and recall are on a 100-point scale.
Precision and recall use TrackEval CLEAR matches at an IoU threshold of
0.5. The last column divides identity switches by matched boxes in thousands.
It helps compare runs that cover very different fractions of the video.

| Tracker | TP | FP | FN | IDSW |
| --- | ---: | ---: | ---: | ---: |
| Covryn, scored | 40,850 | 4 | 1,093,764 | 246 |
| Covryn, equal weight | 597,269 | 4,675 | 537,345 | 8,835 |
| ByteTrack, equal weight | 594,953 | 7,162 | 539,661 | 5,995 |
| OC-SORT, equal weight | 534,560 | 2,426 | 600,054 | 4,541 |

**What changed for Covryn?** Treating the boxes equally recovered 556,419
more pedestrian boxes. It also produced 4,671 more false positives and
8,589 more switches. Even after allowing for the extra matches, the switch
rate more than doubled. More coverage can help an operator find a part in
a recording. A counter can still double-count an object after a switch.

Against ByteTrack at equal weight, Covryn matched 2,316 additional boxes
and had 2,487 fewer false positives. ByteTrack had 2,840 fewer switches
and higher IDF1. Covryn's slightly higher MOTA therefore hides a gap in
identity continuity. OC-SORT led on HOTA and IDF1 and switched IDs
least often. It also missed 62,709 more boxes than Covryn.

| Sequence | HOTA, scored → equal | Recall, scored → equal | ID switches, scored → equal |
| --- | ---: | ---: | ---: |
| MOT20-01 | 31.47 → 48.38 | 19.28% → 56.89% | 20 → 114 |
| MOT20-02 | 26.18 → 42.51 | 21.27% → 52.73% | 180 → 762 |
| MOT20-03 | 2.17 → 38.73 | 0.47% → 52.35% | 16 → 2,571 |
| MOT20-05 | 1.73 → 35.32 | 0.41% → 52.63% | 30 → 5,388 |

## MOT17 with fractional detection scores

We also ran the two options separately on sequences 05, 09 and 11 with two
detectors. These are the same three videos with different detections, so
we keep their scores separate. The videos informed the motion settings
and the recovery rule. These are development measurements.

| Tracker | HOTA | MOTA | IDF1 | FP | FN | IDSW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FRCNN, scored | 49.19 | 53.20 | 59.21 | 244 | 9,799 | 102 |
| FRCNN, recovery | 49.00 | 53.20 | 58.88 | 249 | 9,798 | 99 |
| FRCNN, equal weight | 48.73 | 54.05 | 58.11 | 376 | 9,450 | 136 |
| SDP, scored | 53.06 | 63.89 | 63.55 | 416 | 7,178 | 234 |
| SDP, recovery | 53.03 | 63.93 | 63.50 | 418 | 7,173 | 229 |
| SDP, equal weight | 51.82 | 63.92 | 61.78 | 505 | 7,078 | 239 |

Discarding fractional scores increased false positives and switches for
both detectors. Observation recovery saved a few switches but reduced
HOTA and IDF1 slightly. It is useful to test on stops and reversals. The
results do not justify enabling it across all streams.

## What a guard can hide

The [synthetic controls](../detection/continuity.py) run at 10 fps in both
left-to-right and right-to-left detection order. Only the evaluator sees
the underlying object labels. Each run starts with an empty tracker.

| Situation | Video profile | With observation recovery |
| --- | --- | --- |
| A moving part stops behind the guard for six missing frames | New ID | Kept ID |
| A moving part reverses behind the guard for six missing frames | New ID | Kept ID |
| An identical replacement appears at the stopped part's location | New ID | Incorrectly reused the old ID |
| Two parts keep moving through a hidden crossing | Kept both IDs | Kept both IDs |
| Two parts cross with observations consistent with a turn-back | Both IDs switched | Both IDs switched |

All 18 visible detections were assigned in each of the first three cases.
The stop and replacement send exactly the same observations to the tracker.
When reusing an ID would suppress a count, keep recovery disabled unless
independent evidence supports continuity.

In the visible crossing, adding distinct stable RGB values reduced two
switches to zero. More similar colours still gave two switches. Swapping
the distinct colours when the parts turned back changed zero switches
to two. These controlled inputs do not establish real counting accuracy.

## Reproduce

Follow the [source build, pinned references and data steps](VIDEO.md#reproduce-from-the-source-tree)
through extraction. Use the same thread settings. This experiment reads
the checked-in baseline hashes. It does not require an earlier local run.

```sh
python -m unittest benchmarks.mot.test_run benchmarks.mot.test_evaluate
python -m unittest discover -s tests -p test_continuity.py
python -m benchmarks.detection.continuity
python -m benchmarks.mot.robustness
diff -u benchmarks/mot/robustness_results.json benchmark-output/robustness/robustness_results.json
```

Use `--covryn-only` to skip the two reference trackers. The JSON will then
omit their results. The runner checks input hashes and the scored Covryn
trajectories against the [original report](video_results.json). Each
aggregate uses pooled TrackEval statistics. Prediction files stay under
`benchmark-output/`. All results are local training-split experiments.
