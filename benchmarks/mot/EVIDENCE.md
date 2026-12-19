# Can we withhold a weak observation without losing the person?

**Some false positives can be removed online. The effect depends on the detector.**
Use the [merged tracking profiles](IDENTITY.md) as the reference.
All policies below are experiments under `benchmarks/mot`. The Rust tracker,
Python API, replay and counter are unchanged.

## Question and decision rule

A person can disappear from the evaluated trajectory for one frame, return
with the same ID and still incur a fragmentation. Counting ID switches
alone misses this. The [three-frame test](test_audit.py) demonstrates it
even while recall, IDF1 and HOTA improve.

We require fewer pooled false positives (FP), no loss of pooled HOTA or
IDF1, and for **every video** at least as many matches (TP), no extra ID
switches or fragmentations (Frag), and no lower IDF1 relative to the
original. We also check a stricter external target against both pinned
trackers. Each must be beaten on pooled FP and switches with at least
its recall, HOTA and IDF1. No candidate passed the external target
on these inputs.

## Primary results

Each row uses the same input detections within its group. [Faster R-CNN](evidence_results/frcnn.json)
and [dense](evidence_results/dense.json) are separate training comparisons.
The original is the merged shared-motion profile on MOT17 and the dense
profile on MOT20. FP counts unmatched boxes after distractor handling.
TP and FP count individual frame observations. A single person can
contribute hundreds of matches. Recall is TP / (TP + FN).

| Input | Method | TP ↑ | FP ↓ | Recall ↑ | Switches ↓ | Frag ↓ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 | Original | 58,049 | 1,718 | 51.692% | 442 | 845 | 58.236 | 49.717 |
| MOT17 | Gate | 58,049 | 1,714 | 51.692% | 442 | 845 | 58.238 | 49.718 |
| MOT17 | Observed | 58,111 | 1,652 | 51.748% | 442 | 848 | 58.291 | 50.090 |
| MOT17 | Coverage | 58,124 | 1,652 | 51.759% | 442 | 848 | 58.297 | 50.095 |
| MOT17 | Bridged | 58,062 | 1,714 | 51.704% | 442 | 845 | 58.244 | 49.722 |
| MOT17 | ByteTrack | 57,751 | 1,624 | 51.427% | 625 | — | 55.276 | 47.415 |
| MOT17 | OC-SORT | 55,310 | 879 | 49.253% | 463 | — | 54.400 | 46.973 |
| MOT20 | Original | 599,359 | 4,542 | 52.825% | 3,658 | 37,764 | 53.723 | 44.282 |
| MOT20 | Gate | 599,347 | 4,424 | 52.824% | 3,658 | 37,765 | 53.726 | 44.285 |
| MOT20 | Observed | 599,579 | 4,188 | 52.844% | 3,658 | 37,773 | 53.748 | 44.369 |
| MOT20 | Coverage | 599,690 | 4,188 | 52.854% | 3,656 | 37,746 | 53.754 | 44.375 |
| MOT20 | Bridged | 599,458 | 4,424 | 52.834% | 3,656 | 37,738 | 53.732 | 44.291 |
| MOT20 | ByteTrack | 594,953 | 7,162 | 52.437% | 5,995 | — | 47.597 | 40.563 |
| MOT20 | OC-SORT | 534,560 | 2,426 | 47.114% | 4,541 | — | 47.964 | 40.615 |

The [runner](evidence.py) measures five outputs of the same tracker. **Gate** only withholds
uncertain observations. **Observed** also corrects box geometry.
**Coverage** adds predictions to observed output. **Bridged** adds those
same predictions to the gate output with original box geometry. We added
this last comparison after seeing the Faster R-CNN fragmentation increase.
It reuses the same frozen prediction parameters. It is exploratory.
Prediction rows in the last two variants cannot supply evidence of an
actual detection to a line counter.

On Faster R-CNN, gating alone withheld just four boxes, all in development
videos. The observed variant gained matches on all seven videos but added
two interruptions on 05, one on 10 and four on 13. Reductions elsewhere
left a pooled increase of three. Bridged recovered 13 matches and kept
the switch and fragmentation totals unchanged. On 09 it reduced IDF1
from 61.901 to 61.893 despite one more correct match. That fails our
per-video check.

The MOT20 observed variant removed **354 FP (7.79%)** and gained
220 matches with no added switches. Of those 354 fewer FP, 274 came
from MOT20-05. The other three together contributed 80 fewer FP and
50 more matches. HOTA fell 0.014 on 01. Gate alone lost 12 matches on
05. The corrected output restored the aggregate recall there, but
it added three interruptions on 03 and six on 05.

Coverage emitted 126 additional predictions on MOT20. It gained 111
matches over observed, with the same FP total. Relative to the original
it gained 331 matches, with two fewer switches and 18 fewer interruptions
in aggregate. **MOT20-05 still had five more interruptions.** This
illustrates why we inspect each video. On the same MOT20 inputs, both
observed and coverage beat ByteTrack on FP, recall, switches, IDF1 and
HOTA. OC-SORT retained a 1,762 FP advantage. On Faster R-CNN even
ByteTrack retained a 28 FP advantage.

For the observed variant, matching the merged tracker's TP and switch
requirements across all 11 primary videos did not guarantee continuity.
Only the simple gate on Faster R-CNN passed every local test. None
passed across all four groups.

## Transfer to other detectors

MOT17 provides detections from different models on the same seven scenes.
These **paired detector checks** reuse the same annotated people.
We report each separately. We reran both [ByteTrack and standard OC-SORT](baselines.py)
on the exact inputs. OC-SORT's optional BYTE pass is off. We kept each
implementation's native confirmation and retention policy.

| Input | Method | TP ↑ | FP ↓ | Recall ↑ | Switches ↓ | Frag ↓ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SDP | Original | 75,005 | 2,118 | 66.792% | 695 | 2,083 | 66.584 | 55.763 |
| SDP | Gate | 75,005 | 2,118 | 66.792% | 695 | 2,083 | 66.584 | 55.763 |
| SDP | Observed | 75,036 | 2,108 | 66.819% | 700 | 2,094 | 66.589 | 55.540 |
| SDP | Coverage | 75,038 | 2,108 | 66.821% | 700 | 2,093 | 66.590 | 55.541 |
| SDP | Bridged | 75,007 | 2,118 | 66.793% | 695 | 2,082 | 66.586 | 55.763 |
| SDP | ByteTrack | 74,762 | 1,982 | 66.575% | 837 | 2,332 | 64.893 | 54.389 |
| SDP | OC-SORT | 69,664 | 1,260 | 62.035% | 819 | 1,838 | 61.354 | 50.453 |
| DPM | Original | 42,095 | 8,088 | 37.485% | 492 | 1,344 | 38.552 | 31.186 |
| DPM | Gate | 42,051 | 8,079 | 37.446% | 492 | 1,365 | 38.523 | 31.168 |
| DPM | Observed | 42,067 | 8,087 | 37.460% | 494 | 1,360 | 38.533 | 31.194 |
| DPM | Coverage | 42,095 | 8,091 | 37.485% | 494 | 1,358 | 38.550 | 31.204 |
| DPM | Bridged | 42,079 | 8,083 | 37.471% | 492 | 1,363 | 38.540 | 31.177 |
| DPM | ByteTrack | 39,982 | 5,403 | 35.604% | 437 | 1,137 | 40.079 | 31.773 |
| DPM | OC-SORT | 34,206 | 2,789 | 30.460% | 510 | 1,449 | 35.031 | 27.437 |

- [SDP](evidence_results/sdp.json) triggered no confidence rejections.
  The observed variant gained 31 TP and removed 10 FP but added five
  switches and 11 interruptions. HOTA also fell.
- [DPM](evidence_results/dpm.json) supplied signed scores from −0.5 to
  4.7733. We chose the same monotone sigmoid conversion for every method
  before testing this detector. Zero maps to 0.5. This does not calibrate
  scores as probabilities. The gate lost 44 matches for nine fewer FP.
  ByteTrack beat the observed variant on FP, switches, IDF1 and HOTA
  here while matching fewer boxes. The conclusions depend on that score
  convention and the trackers' existing thresholds.

## How decisions are made

The [policy](support.py) uses the current track update, associated detection
rows, image dimensions and a bounded history. It receives no labels,
sequence names, image pixels or future observations. It never changes
assignment, internal track lifetime or the next tracker update. Zero
lookahead says nothing about processing latency. The isolation checks can
take quadratic time in the number of boxes.

1. **Withhold a single observation.** For scored input, require three
   consecutive confirmed observations, a current and three-frame mean
   confidence below 0.5, and IoU below 0.5 between the previous filtered
   box and the current measurement. For equal-weight input, withhold a
   span of at most three pixels within one pixel of the boundary on that
   axis. Shifting a three-pixel interval by one pixel leaves IoU 0.5.
   For both policies the tracker still receives the entire detection
   stream, including all withheld rows.
2. **Adjust observed boxes.** For scored input with just one side\n   near or beyond the boundary,
   use the median shape of at least three interior boxes to restore half
   the estimated missing extent, capped at half the current span. For
   interior boxes, require three frames of isolation using the enclosing
   rectangles of the measured and filtered boxes. When confidence is at
   least 0.9 and dimensions agree within a factor of 1.1, move the centre
   a quarter of the way toward the measurement. Otherwise widen each axis
   by its absolute centre residual, capped at 25% of that span. For
   equal-weight input, anchor an edge to its measurement if isolated or
   severely cropped on that axis. The edge margin is 5% of the filtered
   span. These are pedestrian shape assumptions.
3. **Try a one-frame prediction.** Require a confirmed unobserved track,
   three consecutive previous observations, a margin of 10% of the box
   on each axis and no overlap with any detection or other confirmed
   track. Each past measurement must overlap the prediction by at least
   0.8 IoU for scored input or 0.7 for equal weights. The latter also
   requires the same ID to have returned after a one-frame gap within
   the past second. A confirmed observation withheld by the gate cannot
   be replaced with a prediction on the same frame.

## Limits on the evidence

We explored multiple treatments on MOT17-02/04/10/13 Faster R-CNN and
MOT20-01/02/03. They included confidence histories, competing assignments,
shifting the centre, resizing and different recovery thresholds. The
scored edge treatment builds on [the earlier geometry study](https://github.com/Abinavmoto/Covryn/pull/14).
The policy was fixed before the remaining streams in this round. Previous
experiments had already used the primary training videos and SDP.
The extra DPM check covers familiar scenes. No public test set, new
camera, robot or industrial line was evaluated.

Development checks explain the conservative choices. On MOT20-03, the
three-pixel gate removed 27 false observations. Expanding that cutoff
to four pixels would also have removed nine correct observations. Those
numbers describe a development sensitivity check on the original boxes.
Even a one-pixel difference matters. A simple one-frame prediction after
three stable observations introduced false positives on MOT20-02.
We added the recent-return requirement after that failure.

These results do not establish a detector-independent win. The next
useful test is to compare against a new labelled camera with independent
visual evidence for the disputed frames. Freeze score calibration on
separate recordings and report erroneous and missed events alongside
per-frame errors. We used public detections, metadata and labels. The experiments
used no image pixels.

## Reproduce

Follow the [pinned environment, data and thread settings](VIDEO.md#reproduce-from-the-source-tree).
Use a wheel built from this source tree. Extract the remaining two detector
streams from the same verified MOT17 archive. Run from the repository root.

```sh
unzip -qn data/MOT17Labels.zip 'train/MOT17-??-SDP/*' 'train/MOT17-??-DPM/*' -d data/MOT17
python -m unittest discover -s benchmarks/mot -t .
for group in frcnn dense sdp dpm; do
  python -m benchmarks.mot.evidence --group "$group"
  diff -u "benchmarks/mot/evidence_results/$group.json" "benchmark-output/evidence/$group/$group.json"
done
```

Each report includes the policy hash, input and output hashes, per-video
scores, pooled scores, event counts and failed comparisons. The
[runner](evidence.py) checks the primary detection inputs and original
trajectories against the merged results before using archived comparison
scores. Dashes mark unavailable Frag values for archived references. In the alternate runs
the runner recomputes both references. Exact hashes may depend on the
toolchain and platform.

In the output folder, `decisions/<sequence>.jsonl` stores
`[frame, track_id, reason]` for each withheld, corrected or predicted row.
Compare the original and variant trajectory files using that key. The
files stay local. Add `--method gate --check` to enforce the local test,
or `--method observed --require-win` for the stricter target. A failed
test exits nonzero after writing the report.
