# Covryn, ByteTrack and OC-SORT on the same detections

This page records the **v0.1.0 baseline**. See the [video profile
experiment](VIDEO.md) for the follow-up on the same inputs and the
separate MOT20 check. The [score and occlusion experiments](ROBUSTNESS.md)
compare equal weighting on MOT20 and test recovery after a hidden stop.
The [dense video comparison](IDENTITY.md) measures ID switches and recall
when active and recently lost tracks compete for the same detection.

For worksite trucks and baggage, see the [industrial comparison](industrial/README.md).
It tests recovery and score history on separate footage using source builds.

**ByteTrack had the best overall tracking scores. OC-SORT switched identities
least often.** Covryn 0.1.0 trailed both across the four headline measures.
We replayed 67,639 public Faster R-CNN detections from all 5,316 frames of
the seven MOT17 training videos. The trackers saw only scored boxes.

| Tracker | HOTA ↑ | DetA ↑ | AssA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ | False positives ↓ | Misses ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 38.10 | 38.47 | 38.40 | 39.88 | 43.93 | 925 | 7,997 | 58,596 |
| ByteTrack | 47.42 | 44.33 | 50.96 | 49.42 | 55.28 | 625 | 1,624 | 54,546 |
| OC-SORT | 46.97 | 43.70 | 50.67 | 48.06 | 54.40 | 463 | 879 | 56,987 |
| OC-SORT with BYTE enabled | 47.31 | 43.94 | 51.13 | 48.28 | 54.61 | 491 | 1,382 | 56,209 |

Scores use percentage points. The final three columns count errors. HOTA
balances detection quality (DetA) and association quality (AssA). MOTA
penalizes misses, false positives and switches against 112,297 evaluated
pedestrian boxes. IDF1 measures how much of the trajectory coverage has
the right identity. A tracker can reduce switches by emitting fewer boxes.
For example, enabling OC-SORT's optional low-score pass recovered 778
misses at the cost of 503 more false positives and 28 more switches.

**Scope.** This is a local comparison on the training split using one public
detector. We did no sequence-specific tuning, training, image inference,
post-hoc interpolation or appearance matching. Published leaderboard scores
use other protocols. The results measure pedestrian tracking and cannot
establish conveyor counting accuracy, robot performance or inference latency.

## Where Covryn struggles

| Sequence | fps | Frames | Detections | Covryn HOTA | ByteTrack HOTA | OC-SORT HOTA | OC-SORT + BYTE HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17-02 | 30 | 600 | 8,186 | 28.73 | 33.66 | 34.43 | 34.77 |
| MOT17-04 | 30 | 1,050 | 28,406 | 44.06 | 52.97 | 52.73 | 53.27 |
| MOT17-05 | 14 | 837 | 3,848 | 39.94 | 43.24 | 41.64 | 42.07 |
| MOT17-09 | 30 | 525 | 3,049 | 45.79 | 47.29 | 45.75 | 46.10 |
| MOT17-10 | 30 | 654 | 9,701 | 26.33 | 40.10 | 40.37 | 40.32 |
| MOT17-11 | 30 | 900 | 6,007 | 39.82 | 53.88 | 51.23 | 51.31 |
| MOT17-13 | 25 | 750 | 8,442 | 29.67 | 46.09 | 45.77 | 45.80 |

MOT17-10 and MOT17-13 account for 5,388 of Covryn's 7,997 false positives
and 512 of its 925 switches. Start by inspecting the association records and
the overlap between emitted and observed boxes on those two sequences.
The aggregate scores alone cannot distinguish motion-model error, matching
mistakes and track lifecycle effects. Reserve separate recordings to test
any changes informed by these results.

[Full precision results, settings and SHA-256 digests](results.json)

## Reproduce

Use the repository root and a separate environment. These commands target
CPython 3.12 on Linux x86-64 with a C compiler and Python development headers
for `cython-bbox`. Other [release wheels](https://github.com/Abinavmoto/Covryn/releases/tag/v0.1.0)
can replace the wheel below. The library itself has no TrackEval dependency.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r benchmarks/mot/requirements.txt \
  'https://github.com/Abinavmoto/Covryn/releases/download/v0.1.0/covryn-0.1.0-cp310-abi3-manylinux_2_28_x86_64.whl#sha256=85b90ba2356d2ca5701cf58e399b5c4f11e837795c6954be197888b79ae1f1ac'
python -m benchmarks.mot.setup_baselines
python -m unittest benchmarks.mot.test_run benchmarks.mot.test_evaluate -v
```

Obtain [MOT17](https://motchallenge.net/data/MOT17/) separately under the
[archive terms](https://motchallenge.net/) (CC BY-NC-SA 3.0 and applicable
source conditions). Credit the MOTChallenge authors and dataset providers.
Use the official labels archive in a fresh data directory. It includes
public detections and training annotations. No image download is needed.

```sh
mkdir -p data/MOT17
curl -fL https://motchallenge.net/data/MOT17Labels.zip -o data/MOT17Labels.zip
echo '0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9  data/MOT17Labels.zip' | sha256sum --check -
unzip -q data/MOT17Labels.zip 'train/MOT17-??-FRCNN/*' -d data/MOT17
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.mot.run
```

The run writes MOTChallenge text files and a report under
`benchmark-output/mot17/`. Supply `--data` to point to a different
`MOT17/train` directory or `--output` to preserve a prior run. Compare both
scores and hashes when checking repeatability.

```sh
python -m benchmarks.mot.run --output benchmark-output/repeat
diff -qr benchmark-output/mot17 benchmark-output/repeat
diff -u benchmarks/mot/results.json benchmark-output/mot17/results.json
```

Two complete runs in the recorded environment produced byte-identical
reports and all 28 tracker files. Across environments, review dependency,
platform and floating-point differences before interpreting any divergence.
Raw detections, annotations, predictions and upstream code stay out of Git.

## Protocol

1. [Load once](run.py) per video. Read the seven FRCNN fields, group by
   one-based frame number and preserve source order within a frame. Convert
   one-based left/top to zero-based corners. For example,
   `2,-1,10.5,1,9,8,0.5` becomes `[9.5,0,18.5,8,0.5]` on frame 2.
   Pass the same read-only arrays to all adapters, including scores below
   0.10. Advance one step per frame, including any empty frames. Start a
   fresh tracker per sequence. The tracker update never receives labels.
2. Use each implementation's native output and confirmation rules. Both
   external trackers get private copies because they rescale boxes in place.
   Passing the original image size twice sets that scale to one. Restore
   the original coordinate convention on output with six decimal places.
   Reject non-finite or inverted boxes and duplicate IDs within a frame.
3. [Score](evaluate.py) using the MOTChallenge pedestrian reader in
   [TrackEval 1.3.0 on PyPI](https://pypi.org/project/trackeval/1.3.0/),
   a [packaged fork](https://github.com/kovalp/TrackEval). Keep standard
   distractor preprocessing. Use IoU 0.50 for CLEAR and Identity. Average
   HOTA over its 19 IoU thresholds (0.05 to 0.95). Each metric's
   `combine_sequences` pools its statistics before summarizing.
   We independently scored the same files with the
   [upstream evaluator](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a)
   with legacy NumPy type aliases restored. All 256 values matched exactly.

### What differs between trackers

- **Covryn.** Use the [release replay settings](https://github.com/Abinavmoto/Covryn/blob/v0.1.0/python/covryn/replay.py)
  with high and new-track thresholds changed from 0.35 to 0.50. Scale the
  longer side to 416 reference pixels. Use source timestamps
  `(frame - 1) / fps`, a single pedestrian class, two hits for confirmation,
  0.5 s active age and 1.5 s lost age. Emit confirmed, currently observed
  filtered boxes back in source pixels. Scores at 0.10 and 0.50 enter the
  low and high passes respectively.
- **[ByteTrack](https://github.com/FoundationVision/ByteTrack/tree/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99).**
  Use `track_thresh=0.5`, birth threshold 0.6, `match_thresh=0.8`,
  `mot20=False` and `track_buffer=30` scaled by source fps / 30.
  Emit the activated tracks returned by `BYTETracker.update`.
- **[OC-SORT](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b).**
  Call `OCSort.update` with `det_thresh=0.5` and default IoU association,
  `max_age=30` frames regardless of fps, `min_hits=3`, IoU threshold 0.3,
  `delta_t=3` and inertia 0.2. Report the default `use_byte=False` and a
  separate run with only `use_byte=True` changed.

Both external implementations use scores strictly above 0.50 for the first
pass. ByteTrack and OC-SORT with BYTE use scores strictly between 0.10 and
0.50 for low-score matching. The shared input includes six rows exactly at
0.50 and twelve exactly at 0.10. Threshold boundaries, confirmation rules
and lifetime differences belong to the implementations being compared.

### Upstream code

[Setup](setup_baselines.py) fetches nine files including both MIT licenses
from pinned revisions. The [adapters](baselines.py) check each SHA-256 at
load time, then import private temporary copies. ByteTrack's unused Torch
and OpenCV imports are omitted, sibling imports made relative and legacy
`np.float` replaced with `float`. One backslash in an OC-SORT explanatory
string is escaped for Python 3.12. The algorithm code and cached sources
retain their original numerical behavior. To use an existing cache set
`COVRYN_MOT_BASELINES` to the directory containing `bytetrack/` and
`ocsort/` with the pinned repository paths. The run itself works offline.
