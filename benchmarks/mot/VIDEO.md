# Video tracking accuracy

[Video preset](../../docs/MULTI_OBJECT_TRACKING.md#video-profile-source-builds) · [Per-sequence results and SHA-256 hashes](video_results.json) · [Parameter trials](selection.tsv) · [Original benchmark](README.md)

We compared Covryn's opt-in video profile with the v0.1.0 benchmark on
the same detections. The new profile requires a plausible overlap with
the predicted box. It can leave a track unmatched when two marginal links
would displace a stronger one. The estimated box is still the filtered
output, and each link still points to the original detection row.

## MOT17 training results

All 67,639 public Faster R-CNN detections across seven videos and 5,316
frames. Higher HOTA, MOTA and IDF1 are better. The last three columns
are counts of errors. The trackers had no access to images or labels.

| Tracker | HOTA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ | False positives ↓ | Misses ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 38.10 | 39.88 | 43.93 | 925 | 7,997 | 58,596 |
| Calibration only | 47.03 | 48.77 | 54.36 | 720 | 2,125 | 54,687 |
| Overlap, gate 25 | 47.76 | 49.14 | 55.55 | 702 | 1,661 | 54,752 |
| **Video, gate 400** | 48.20 | 49.37 | 56.35 | 581 | 1,698 | 54,582 |
| ByteTrack | 47.42 | 49.42 | 55.28 | 625 | 1,624 | 54,546 |
| OC-SORT | 46.97 | 48.06 | 54.40 | 463 | 879 | 56,987 |

**These videos informed the final settings.** Treat the numbers as development
results. The earlier [comparison](README.md) describes the upstream tracker
revisions, lifecycle differences and TrackEval protocol. All seven original
Covryn output files reproduce the recorded SHA-256 hashes. ByteTrack and
OC-SORT retain the original settings, with OC-SORT's optional BYTE pass off.

| MOT17 FRCNN | HOTA, original → video | IDF1, original → video | ID switches, original → video |
| --- | ---: | ---: | ---: |
| 02 | 28.73 → 35.96 | 34.58 → 41.94 | 144 → 45 |
| 04 | 44.06 → 54.27 | 49.09 → 63.33 | 105 → 34 |
| 05 | 39.94 → 45.77 | 52.85 → 57.78 | 71 → 44 |
| 09 | 45.79 → 50.25 | 58.40 → 61.67 | 22 → 18 |
| 10 | 26.33 → 38.47 | 32.10 → 44.71 | 239 → 211 |
| 11 | 39.82 → 50.81 | 48.80 → 58.85 | 71 → 40 |
| 13 | 29.67 → 46.63 | 35.02 → 56.01 | 273 → 189 |

The video profile reduced ID switches on every FRCNN sequence. Sequences
10 and 13 still account for 400 of 581 switches. On these seven videos
ByteTrack had 74 fewer false positives, 36 fewer misses and slightly higher
MOTA. OC-SORT had 118 fewer switches and 2,405 more misses. The competing
trackers kept their original settings throughout our tuning.

## What changed and why

1. **Calibration.** We tried motion and lifetime settings on FRCNN sequences
   02, 04, 10 and 13. In 416-pixel reference coordinates the original
   benchmark used a measurement variance of 100. Changing that to 4 alone
   raised HOTA from 37.18 to 45.18 on these four videos. The calibrated
   comparison also limits active age to 1.5 processed frame intervals, sets
   the reactivation IoU floor to 0.20 and raises the birth score to 0.60.
   It keeps the original assignment objective and NIS gate of 25.
2. **Overlap.** The initial profile used the calibrated settings plus
   confidence-weighted overlap for strong detections and a stricter overlap
   floor for weak detections. We selected trial n4 for a balance of HOTA,
   identity switches and false positives. On the other three sequences
   (05, 09, 11), HOTA improved from 41.45 to 46.51 but ID switches rose
   from 164 to 222. On their SDP detections, switches rose from 311 to 637.
   Sequence 05 accounted for most of the regression.
3. **Motion gate.** Smaller measurement noise reduces smoothing but also
   makes the normalized innovation squared (NIS) gate tighter. A valid
   overlapping box can fail that gate. We tested limits of 100, 400, 1,600
   and 1,000,000 on both detector streams for 05, 09 and 11. We chose 400
   (trial r2). It gave the best HOTA and fewest ID switches in that sweep
   on both streams. On the first four videos the wider gate slightly
   reduced HOTA (48.04 to 47.95) and IDF1 (55.77 to 55.65).
   This is a loose outlier check paired with mandatory
   overlap. Using it with ordinary maximum-cardinality assignment could let
   unrelated detections refresh a track.

### Diagnostic sequences 05, 09 and 11

| Tracker | HOTA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ | False positives ↓ | Misses ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 41.45 | 48.11 | 52.39 | 164 | 854 | 10,231 |
| Calibration only | 46.47 | 51.97 | 54.53 | 213 | 239 | 9,961 |
| Overlap, gate 25 | 46.51 | 52.06 | 54.69 | 222 | 210 | 9,961 |
| **Video, gate 400** | 49.19 | 53.20 | 59.21 | 102 | 244 | 9,799 |
| ByteTrack | 49.19 | 53.58 | 57.67 | 105 | 208 | 9,749 |
| OC-SORT | 47.07 | 50.63 | 55.03 | 79 | 123 | 10,500 |

The same scenes have 15,883 public SDP boxes across 2,262 frames. Their
confidence distribution differs from FRCNN. We score them separately to
avoid counting the same people twice.

| Tracker | HOTA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ | False positives ↓ | Misses ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 44.01 | 53.93 | 54.40 | 311 | 1,658 | 8,018 |
| Calibration only | 46.23 | 60.12 | 53.99 | 629 | 425 | 7,591 |
| Overlap, gate 25 | 46.03 | 60.31 | 54.01 | 637 | 359 | 7,608 |
| **Video, gate 400** | 53.06 | 63.89 | 63.55 | 234 | 416 | 7,178 |
| ByteTrack | 52.88 | 64.66 | 63.08 | 198 | 354 | 7,108 |
| OC-SORT | 49.31 | 59.44 | 59.75 | 180 | 256 | 8,356 |

The [trial table](selection.tsv) lists the retained development comparisons
and the follow-up gate sweep. Overlap trials used 416 reference pixels,
two hits for confirmation, low/high cutoffs of 0.10/0.50, and 256 tracks
and detections per frame. The final factory scales variances to the longer
side of the image and accepts source pixels directly. The
input detections and timestamps are the same for every tracker.

## Separate check on all four MOT20 training videos

We froze the video settings before scoring MOT20-01 and then extended
the check to the other three videos without changing the settings.
We used [MOT20](https://motchallenge.net/data/MOT20/) preprocessing
in TrackEval. These 8,931 frames at 25 fps have a different input problem.
The labels archive we used contains only 0 and 1 in the detection score
column. Both profiles receive 661,143 rows. They ignore all 613,447
zero-score rows, leaving 47,696 candidates. The weak matching pass
receives no candidates.

| Tracker | HOTA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ | False positives ↓ | Misses ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 7.67 | 2.75 | 3.82 | 938 | 4,932 | 1,097,593 |
| **Video, gate 400** | 10.69 | 3.58 | 5.66 | 246 | 4 | 1,093,764 |

| MOT20 | Eligible rows / total | Frames with no eligible rows | HOTA, original → video | ID switches, original → video | Video misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| 01 | 4,367 / 12,610 | 0 | 22.51 → 31.47 | 97 → 20 | 16,040 |
| 02 | 37,515 / 89,837 | 0 | 18.47 → 26.18 | 706 → 180 | 121,825 |
| 03 | 2,044 / 177,347 | 1,162 | 1.36 → 2.17 | 61 → 16 | 312,198 |
| 05 | 3,770 / 381,349 | 1,259 | 1.58 → 1.73 | 74 → 30 | 643,701 |

**Both profiles miss most pedestrians.** The video profile matched
40,850 of 1,134,614 evaluated boxes (3.60% recall at the CLEAR threshold).
It recovered 3,829 more boxes and switched IDs less often, but 2,421 frames have
no eligible observations. On 03 and 05 even the improved IDF1 stays
below 1. The low false positive and switch counts reflect this limited
coverage. Check the distribution of confidence scores before applying
these cutoffs to a new detector.

The [follow-up experiment](ROBUSTNESS.md) gives all supplied boxes equal
weight on these four videos. It also checks what happens if we ignore
fractional scores on MOT17 or use the last observed location after a gap.

The synthetic [conveyor controls](../detection/occlusion.md) still produce
0 switches across the two short gaps, 1 after expiry and 2 when the boxes
cross. A physical part counter needs independent labels for missed and
duplicate events. No real conveyor accuracy or safety claim follows.

## Reproduce from the source tree

Use CPython 3.12 on Linux x86-64 with Rust 1.87+, a C compiler and Python
development headers. Install from this checkout because the 0.1.0 release
wheel lacks the video factory. The package version in the JSON is the source
tree's pre-release version. The raw report identifies the new profile.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install . -r benchmarks/mot/requirements.txt
python -m benchmarks.mot.setup_baselines
python -m unittest benchmarks.mot.test_run benchmarks.mot.test_evaluate
```

Read the [MOTChallenge terms](https://motchallenge.net/) and obtain the
datasets separately. Credit the MOTChallenge authors and dataset providers.
Use a fresh data directory. Only public detections, annotations and sequence
metadata are needed.

```sh
mkdir -p data/MOT17
curl -fL https://motchallenge.net/data/MOT17Labels.zip -o data/MOT17Labels.zip
curl -fL https://motchallenge.net/data/MOT20Labels.zip -o data/MOT20Labels.zip
echo '0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9  data/MOT17Labels.zip' | sha256sum --check -
echo '95decf629c332f80ace18024bf876996e6be89908ec593f05cda000270d6d9ad  data/MOT20Labels.zip' | sha256sum --check -
unzip -q data/MOT17Labels.zip 'train/MOT17-??-FRCNN/*' 'train/MOT17-05-SDP/*' 'train/MOT17-09-SDP/*' 'train/MOT17-11-SDP/*' -d data/MOT17
unzip -q data/MOT20Labels.zip 'MOT20Labels/train/MOT20-??/*' -d data
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.mot.video
diff -u benchmarks/mot/video_results.json benchmark-output/video/video_results.json
```

[The runner](video.py) keeps held and predicted-only tracks out of scoring.
It checks the original input hashes and Covryn output hashes for FRCNN.
If a hash differs, check the dataset, toolchain, floating-point behavior
and wheel first. TrackEval combines sequence statistics before computing
each aggregate. The release regression, calibration alone, initial overlap
and final video profile are keyed by `covryn`, `calibrated`, `overlap25`
and `video` respectively. The trajectory files remain in ignored output
directories. The two binary-score configurations are kept separate from
all MOT17 summaries.
