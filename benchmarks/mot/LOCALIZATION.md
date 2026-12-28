# How many false positives come from misplaced boxes?

**Decision: keep live tracking unchanged.** On recorded video, refining boxes
with up to four future observations reduced false positives on all 11 primary
videos. An alternate detector exposed a recall regression on MOT17-04-SDP.
The [Python replay option](../../docs/MULTI_OBJECT_TRACKING.md#refine-recorded-boxes-in-python)
is experimental and **off by default**. Without `--refine`, `covryn-replay`
writes the same records as the current online tracker. The option uses up to
four future frames, about 160 ms at a steady 25 fps, so it is for offline or
recorded video only. It is not a live tracker.

## Question and acceptance criteria

A box that misses the required overlap can count as both a false positive
and a missed pedestrian. Can we fix some of these errors while keeping
every original frame, track ID and detection link?

We compared the [online profiles](IDENTITY.md) and replay on identical public
detections. For each group we required fewer pooled false positives (FP),
no increase in pooled ID switches, no loss in pooled IDF1 or HOTA, and at
least as many true positives (TP) **on every video**. The evaluator checks
integer counts before rounding. It verifies the input hashes and the
online trajectory bytes, then checks every emitted frame and ID in order.

| Input and raw results | FP ↓ | TP ↑ | Recall ↑ | ID switches ↓ | IDF1 ↑ | HOTA ↑ | Outcome |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [MOT17 Faster R-CNN, 7 videos](refinement_results/frcnn_results.json) | 1,718 → 1,656 | 58,049 → 58,110 | 51.692% → 51.747% | 442 → 429 | 58.236 → 58.267 | 49.717 → 50.072 | Pass |
| [MOT20 equal weight, 4 videos](refinement_results/dense_results.json) | 4,542 → 4,259 | 599,359 → 599,636 | 52.825% → 52.849% | 3,658 → 3,557 | 53.723 → 53.781 | 44.282 → 44.972 | Pass |
| [MOT17 SDP, 05/09/11](refinement_results/sdp_results.json) | 380 → 369 | 14,608 → 14,621 | 67.386% → 67.446% | 163 → 158 | 66.678 → 66.778 | 55.445 → 56.192 | Pass |
| [MOT17 SDP, 02/04/10/13](refinement_results/sdp_extra_results.json) | 1,738 → 1,699 | 60,397 → 60,431 | 66.649% → 66.687% | 532 → 498 | 66.562 → 66.654 | 55.823 → 56.628 | **Fail on 04** |

Left values are online and right values are replay. TrackEval pools
statistics within each row. Recall is TP / (TP + FN) at 0.5 intersection
over union (IoU). SDP uses the same videos with different detections.
These are training data. Treat the 11 videos as the units of evidence.
Counting correlated boxes or repeated scenes as independent trials would
overstate certainty.

**What changed?** Only the box coordinates used for evaluation. CLEAR can
match the same ID to a different labelled person when geometry changes.
This changes measured ID switches even though the tracker made exactly
the same assignments. Preprocessing can also exclude a different number
of distractors. On MOT20, 283 fewer FP came with 277 extra TP and six
fewer evaluated rows. The replay emitted all 656,619 original rows.
These results do not establish fewer background alarms or more accurate
conveyor counts. Online OC-SORT still had fewer FP (879 and 2,426 on
the two primary groups). A delayed result has a different latency budget.

## Development and controls

We used MOT17-02/04/10/13 Faster R-CNN and MOT20-01/02/03 to explore
localization. On those three crowded videos, 1,193 of 2,653 FP overlapped
an unmatched pedestrian at IoU 0.40 to below 0.50. Only 42 reached 0.50
against any pedestrian. This suggested checking position errors before
suppressing more tracks. Proximity alone does not prove identity.

We screened simple changes by replaying saved associations with CLEAR
matching and checking the baseline counts. The following negative results
informed the design. They are exploratory diagnostics.

- Widening every box by 10% on MOT20-03 reduced FP from 2,111 to 2,045.
  Mean overlap on the original matches fell from 0.854 to 0.812, and the
  number reaching IoU 0.75 fell from 147,803 to 139,904. We rejected it.
- Moving each box a quarter of the way toward its current detection on
  the three MOT20 development videos reduced FP from 2,653 to 2,590 but
  raised switches from 1,682 to 1,770.
- On the four Faster R-CNN development videos, using half the median
  centre error of the latest three updates, limited to the direction and
  distance of the current detection, cut FP from 1,484 to 1,463.
  Switches rose from 361 to 368 and 02 lost five matches. A rolling
  median size adjustment and a frame-wide median shift also lost matches
  on at least one video. We kept these corrections out of the tracker.

### Two rounds of replay

1. We explored lag lengths of 2, 4, 6 and 10 frames and compared bounded
   and unbounded corrections. We froze a four-frame lag and a 12% cap
   before checking the other videos for this experiment. The
   [first run](refinement_results/unguarded.json) reached 1,663 FP on
   Faster R-CNN, 4,150 on MOT20 and 365 on the first three SDP streams.
   MOT17-11-FRCNN and MOT17-09-SDP each lost one net match. On 11,
   six of eight previously matched predictions that lost their match
   extended beyond the image.
2. We added one rule across both profiles. A filtered box or associated
   measurement touching or crossing a frame edge stops refinement on
   both sides of that observation. Truncation can bias both size and
   centre. This fixed the two regressions at a cost of 109 more MOT20
   FP than the first run. We kept the rule fixed for the four additional
   SDP streams. Their [online outputs](shared_motion_sdp_extra_results.json)
   had already been measured in the identity work. Their replay results
   had not informed the rule.

**Counterexample.** On MOT17-04-SDP, FP rose from 101 to 105 and TP fell
from 35,697 to 35,690. Switches fell from 98 to 91. Even predictions
whose coordinates stay fixed can lose a match when neighbouring boxes
move. Inspect track 36 around frames 355–381. The net loss includes three
fewer evaluated predictions after distractor handling. The failed check
remains in the runner. On MOT17-02-FRCNN, IDF1 also fell 0.043 points
despite the pooled gain. No settings were changed after the second round.

## Did box alignment improve away from the scoring threshold?

We fixed the original CLEAR matches after distractor removal and compared
each original and refined prediction to the **same labelled box**. This
excludes newly recovered matches. The last column counts original pairs
that now fall below 0.50, even if a different assignment is possible.

| Input and paired data | Original pairs | Mean IoU | Pairs at IoU ≥ 0.75 | Pairs at IoU ≥ 0.90 | Below 0.50 after |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Faster R-CNN](refinement_results/frcnn_paired.json) | 58,049 | 0.8791 → 0.8841 | 52,164 → 52,506 | 33,130 → 35,413 | 117 |
| [MOT20](refinement_results/dense_paired.json) | 599,359 | 0.8679 → 0.8789 | 551,402 → 559,254 | 244,913 → 293,191 | 1,182 |
| [SDP 05/09/11](refinement_results/sdp_paired.json) | 14,608 | 0.8633 → 0.8745 | 13,028 → 13,277 | 6,133 → 7,210 | 21 |
| [SDP 02/04/10/13](refinement_results/sdp_extra_paired.json) | 60,397 | 0.8531 → 0.8632 | 52,915 → 53,820 | 21,207 → 25,307 | 122 |

## How replay uses later observations

The [refiner](../../python/covryn/refinement.py) uses the difference between
each future detection and its filtered box after the update. It applies
separate weights to centres and extents. The weights approximate fixed-lag
Kalman smoothing with a nominal steady-state covariance, independent axes,
constant velocity and random-walk size. Dense weights use the 25 Hz
reference model. Shared-motion noise is frame-normalized. Gains ignore
track age, variation in cadence and uncertainty in the common translation.
An independent matrix smoother checks the nominal small-error case.

Each future residual is limited to 12% of the starting width or height
on its axis before weighting. Use at most four consecutive confirmed,
observed updates of the same ID. Stop at missing observations, frame edges,
or intervals outside 0.5–1.5 nominal frame periods. Flush shorter windows
at end of stream. A mistaken link can still move earlier boxes. Future
observations never enter the online filter.

## Reproduce

Follow the [source build and data instructions](VIDEO.md#reproduce-from-the-source-tree)
through extraction and thread settings. Use the current checkout and pinned
TrackEval dependencies. Extract the four additional SDP streams from the
same verified archive. Run from the repository root.

```sh
unzip -qn data/MOT17Labels.zip 'train/MOT17-??-SDP/*' -d data/MOT17
python -m unittest benchmarks.mot.test_refinement
python -m unittest discover -s tests -p 'test*refinement.py'
for group in frcnn dense sdp sdp_extra; do
  python -m benchmarks.mot.refinement --group "$group"
  python -m benchmarks.mot.paired --group "$group" > "benchmark-output/refinement/${group}_paired.json"
done
python -m benchmarks.mot.refinement --group sdp_extra --check
```

The last command should exit nonzero with `Recall fell on MOT17-04-SDP`.
The other three groups pass `--check`. Each run writes its report before
checking scores. Compare the JSON with [the archived runs](refinement_results).
Use `--unguarded` on the first three groups to reproduce the first round in
`benchmark-output/refinement-unguarded`. The refactored code has a new
source hash. The original unguarded trajectory hashes reproduce exactly.

**Next test.** On new labelled cameras, separate isolated background alarms,
competing detections and near misses. Freeze both settings and the latency
budget before inspecting labels. Report each camera separately and retain
the per-camera recall requirement. Measure false crossing events per hour
on a labelled line before making claims about machine counts.
