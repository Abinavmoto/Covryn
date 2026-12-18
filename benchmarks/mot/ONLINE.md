# Can we reduce false positives without waiting for another frame?

**Yes on both primary inputs. OC-SORT still has fewer false positives.**
The experiment reduced false positives by 3.32% on MOT17 Faster R-CNN
and 1.98% on MOT20 relative to [the online profiles](IDENTITY.md).
None of the 11 videos lost a match or added an ID switch. A second MOT17
detector exposed regressions. The prototype stays in the research harness.
It leaves library defaults, track assignments and the existing replay and
counting tools unchanged.

## Primary comparisons

We used the public training sequences and identical detection files. Each
tracker retained its own confirmation rules. The [MOT20 comparison](ROBUSTNESS.md)
gives every candidate equal weight. Standard OC-SORT uses the pinned revision
with its optional BYTE pass off. CLEAR counts a match at IoU 0.5. Recall is
TP / (TP + FN). TrackEval combines per-sequence statistics within each group.

| Input | Method | FP ↓ | TP ↑ | Recall ↑ | Switches ↓ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 | [Shared motion](shared_motion_results.json) | 1,718 | 58,049 | 51.692% | 442 | 58.236 | 49.717 |
| MOT17 | [Current-frame estimate](online_results/frcnn_results.json) | 1,661 | 58,107 | 51.744% | 442 | 58.284 | 50.099 |
| MOT17 | [OC-SORT](video_results.json) | 879 | 55,310 | 49.253% | 463 | 54.400 | 46.973 |
| MOT20 | [Dense](dense_results.json) | 4,542 | 599,359 | 52.825% | 3,658 | 53.723 | 44.282 |
| MOT20 | [Current-frame estimate](online_results/dense_results.json) | 4,452 | 599,446 | 52.833% | 3,658 | 53.731 | 44.326 |
| MOT20 | [OC-SORT](robustness_results.json) | 2,426 | 534,560 | 47.114% | 4,541 | 47.964 | 40.615 |

We still need **783 fewer FP on MOT17** and **2,027 fewer on MOT20** for
strict wins, while preserving coverage and identity. FP here counts unmatched
predictions after distractor handling. A misplaced box can produce both a
false positive and a miss. These scores do not measure false alarms per
hour, duplicate counts on a conveyor or identity on unseen cameras.

### Changes from the merged tracker

| Video | Δ FP | Δ TP | Δ switches |
| --- | ---: | ---: | ---: |
| MOT17-02 | −2 | +3 | 0 |
| MOT17-04 | −16 | +16 | 0 |
| MOT17-05 | −2 | +2 | 0 |
| MOT17-09 | −8 | +8 | 0 |
| MOT17-10 | −15 | +15 | 0 |
| MOT17-11 | −2 | +2 | 0 |
| MOT17-13 | −12 | +12 | 0 |
| MOT20-01 | −4 | +4 | 0 |
| MOT20-02 | 0 | 0 | 0 |
| MOT20-03 | −20 | +18 | 0 |
| MOT20-05 | −66 | +65 | 0 |

MOT20-05 accounts for 66 of the 90 fewer FP. Removing it leaves 24 fewer
FP and 22 more matches. IDF1 increased on every primary video. HOTA fell
0.013 points on MOT20-01. The small gains and the limited number of scenes
warrant caution.

## What changed in the current frame?

The [estimator](extent.py) receives one update, the detection rows associated
with it and the image size. It returns a separate box per confirmed,
observed track. It cannot see another frame and feeds nothing back. The
[runner](online.py) checks the original trajectory against the archived
SHA-256 hash and requires identical frame and ID order. The two primary runs
kept all 720,261 original rows. TrackEval may ignore different rows or
assign them to different people after a geometry change.

The meaning of a box matters. In the four MOT17 development videos, 13,402
pedestrian annotations extend more than two pixels beyond the image. In
the three MOT20 development videos, zero do. We selected the output
convention explicitly using this development evidence. The estimator
does not receive a sequence name, labels, or a detector name.

- **Full extent.** If exactly one side of a measurement is within 5% of
  the filtered span of the corresponding image edge, estimate the missing
  dimension using the median filtered aspect ratio of at least three
  interior same-class observations. Hold the opposite side fixed and
  restore half the estimated shortfall, capped at half the original span.
  This assumes similar shapes and may produce coordinates outside the image.
- **Visible extent.** For isolated detections near an edge, use the
  measured coordinate on the affected side. Keep the other sides filtered.
  This does not promise every output is clipped to the frame.
- **Scored interior boxes.** When the score is at least 0.90 and measured
  and filtered dimensions agree within a factor of 1.10 on both axes,
  shift an isolated box one quarter of the way towards its measured centre.
  Keep its size. Isolated means no positive intersection with any other
  emitted box in either the measurement set or the filtered set.

Measurements already outside the image receive no correction. The scored
experiments use full extent and the dense experiment uses visible extent.
The prototype can make quadratic overlap checks. Zero lookahead specifies
a dependency on data, without any guarantee about computation time.

We developed these choices on MOT17-02/04/10/13 Faster R-CNN and
MOT20-01/02/03. We compared edge margins, the object's own prior shape,
current peers, centre corrections and overlap restrictions. For example,
using an edge correction even with competing neighbours recovered more
matches on MOT20-03 but added two switches. We froze settings before
evaluating the remaining streams in this round. Prior work had inspected
these training videos, so there is no blind test result.

## Detector transfer failed

Both SDP groups reuse MOT17 scenes. Keep them separate from Faster R-CNN
and from each other. On the [first three streams](online_results/sdp_results.json)
FP fell 380 → 376 and switches stayed at 163, but HOTA fell 55.445 → 55.429.
On the [additional four](online_results/sdp_extra_results.json), FP stayed
at 1,738 and switches rose 532 → 541. All four gained matches. Sequence 04
added 13 FP, cancelling the other three reductions. The [pinned OC-SORT
comparison](online_results/ocsort_sdp_results.json) recorded 256 and 1,004
FP respectively.

We disabled only the centre adjustment after seeing these results. On
[Faster R-CNN](online_results/edges/frcnn_results.json) the edge rule alone
removed 44 false positives, compared with 57 for both adjustments. On
[SDP 05/09/11](online_results/edges/sdp_results.json) it produced 377 FP
and 163 switches. On [SDP 02/04/10/13](online_results/edges/sdp_extra_results.json)
it produced 1,748 FP and 533 switches. Disabling the centre adjustment reduced
the switch penalty on those four streams but increased FP. We retained the original settings.

## How far can box selection alone go?

We used labels **after inference** for a separate optimistic bound. Keep
every emitted row and give a perfect selector the choice of exactly one
whole box per row from the filtered estimate, the associated detection or
the current-frame estimate. A second calculation also allows translating
the filtered box up to 10% of its width horizontally and 10% of its height
vertically, keeping its size fixed.

| Input | FP lower bound with three choices | FP lower bound with translation | OC-SORT FP |
| --- | ---: | ---: | ---: |
| [MOT17 Faster R-CNN](online_results/frcnn-bound.json) | 1,416 | 1,031 | 879 |
| [MOT20](online_results/dense-bound.json) | 3,042 | 2,093 | 2,426 |
| [SDP 05/09/11](online_results/sdp-bound.json) | 335 | 285 | 256 |
| [SDP 02/04/10/13](online_results/sdp_extra-bound.json) | 1,502 | 1,189 | 1,004 |

For each frame, [the diagnostic](box_bound.py) links each row to every
label it could reach at IoU 0.5 under the allowed choices. It gives
each qualifying distractor a slot, since preprocessing can remove at most
one row per distractor. It then maximizes the number of distinct rows
assigned to distinct labels, ignoring identity continuity. Any actual set
of true positives and ignored rows must fit inside that matching. The
unassigned row count is therefore a **lower bound** on FP. TrackEval may
do worse. This is neither an achievable tracker score nor a limit on
resizing, blending, changing associations or changing the set of outputs.

Even with perfect information, choosing among the three boxes cannot win
on either primary group. The translation bound leaves room on MOT20.
The next experiment should test a new source of position evidence through
occlusion, or recover genuine missed objects while rejecting unsupported
tracks. Require per-video recall and switch checks again.

## Reproduce

Follow [the pinned environment and data setup](VIDEO.md#reproduce-from-the-source-tree)
through archive extraction and the single-thread settings. Include the
four extra SDP streams. From the repository root run the following.

```sh
unzip -qn data/MOT17Labels.zip 'train/MOT17-??-SDP/*' -d data/MOT17
python -m unittest benchmarks.mot.test_extent benchmarks.mot.test_online
python -m benchmarks.mot.ocsort_sdp
for group in frcnn dense sdp sdp_extra; do
  python -m benchmarks.mot.online --group "$group"
  python -m benchmarks.mot.box_bound --group "$group" > "benchmark-output/online/$group-bound.json"
done
for group in frcnn sdp sdp_extra; do
  python -m benchmarks.mot.online --group "$group" --edges-only
done
```

Compare JSON in `benchmark-output/online` with [these reports](online_results)
and `benchmark-output/online-edges` with [the edge controls](online_results/edges).
To reproduce the primary OC-SORT references use the [scored](VIDEO.md#reproduce-from-the-source-tree)
and [equal-weight](ROBUSTNESS.md#reproduce) runners. For SDP use the
`ocsort_sdp` report above. The checkout includes the original
[three](shared_motion_sdp_results.json) and [four](shared_motion_sdp_extra_results.json)
SDP baseline results and trajectory hashes.

Add `--check` to the online runner to require fewer pooled FP, no per-video
loss of matches or increase in switches, and no pooled IDF1 or HOTA loss.
Both primary groups pass. Both SDP groups fail. Add `--require-win` to
also require strictly fewer FP and switches than OC-SORT with at least its
recall, IDF1 and HOTA. **All four groups fail this stronger test.**
Reports are written before checking the criteria.
