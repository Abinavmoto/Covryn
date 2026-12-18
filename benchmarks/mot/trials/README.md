# Can a live tracker reject more errors without breaking identities?

**Keep the merged tracker.** The combined policy reduced false positives
(FP) and increased matches on each of the 11 primary training videos.
It also introduced new interruptions and three extra ID switches on
MOT20. The earlier [observation experiment](../EVIDENCE.md) still
recorded fewer FP on both groups. All four new policies missed the
OC-SORT target. No library, counter or default configuration changed.

## What would count as a win?

* Against [merged Covryn](../IDENTITY.md), require fewer pooled FP,
  no lower pooled HOTA or IDF1, and, in **each video**, no fewer
  matches, no more switches or fragmentations and no lower IDF1.
* Against standard OC-SORT, require strictly fewer pooled FP and
  switches with at least its recall, IDF1 and HOTA on identical inputs.
  This means at most **878 FP on FRCNN** and **2,425 FP on MOT20**.
* Report the identity cost at person level too. The same ID can come back
  after a missed frame and count as a fragmentation without a switch.

[TrackEval](../evaluate.py) pools statistics across videos. Recall is
TP / (TP + FN) at CLEAR IoU 0.5. Frag counts interruptions. Dashes
indicate values unavailable for the pinned references. One FP is one erroneous
box in one frame. This metric does not measure unique objects or
incorrect conveyor counts.

| Training input | Method | FP | TP | Recall % | Switches | Frag | IDF1 | HOTA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [FRCNN](results/frcnn.json) | OC-SORT | 879 | 55,310 | 49.253 | 463 | — | 54.400 | 46.973 |
| | Merged Covryn | 1,718 | 58,049 | 51.692 | 442 | 845 | 58.236 | 49.717 |
| | Earlier observed | 1,652 | 58,111 | 51.748 | 442 | 848 | 58.291 | 50.090 |
| | Reject high risk | 1,708 | 58,041 | 51.685 | 440 | 844 | 58.239 | 49.719 |
| | Adaptive motion | 1,694 | 58,073 | 51.714 | 442 | 850 | 58.249 | 49.797 |
| | Projection | 1,676 | 58,091 | 51.730 | 442 | 846 | 58.282 | 49.974 |
| | Combined | 1,659 | 58,108 | 51.745 | 442 | 852 | 58.289 | 49.845 |
| [MOT20](results/dense.json) | OC-SORT | 2,426 | 534,560 | 47.114 | 4,541 | — | 47.964 | 40.615 |
| | Merged Covryn | 4,542 | 599,359 | 52.825 | 3,658 | 37,764 | 53.723 | 44.282 |
| | Earlier observed | 4,188 | 599,579 | 52.844 | 3,658 | 37,773 | 53.748 | 44.369 |
| | Reject high risk | 4,472 | 599,283 | 52.818 | 3,658 | 37,789 | 53.720 | 44.280 |
| | Adaptive motion | 4,539 | 599,366 | 52.826 | 3,658 | 37,769 | 53.724 | 44.309 |
| | Projection | 4,285 | 599,612 | 52.847 | 3,661 | 37,775 | 53.747 | 44.370 |
| | Combined | 4,281 | 599,618 | 52.848 | 3,661 | 37,780 | 53.745 | 44.351 |

## Where did it fail?

The [paired audit](paired.py) reconstructs CLEAR matches and verifies
the totals against TrackEval. It compares the same annotated person at
the same frame and restores original tracker IDs after preprocessing.
Numeric ID comparisons only apply within variants of the same tracker.

| Combined vs merged | Matches gained | Matches lost | People with fewer matches | People with more interruptions | People with more switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| FRCNN | 82 | 23 | 10 | 12 | 0 |
| MOT20 | 354 | 95 | 40 | 40 | 5 |

These are sequence-local person counts. On MOT20, 31 switch events
appeared and 28 disappeared. Five people had more switches overall.
MOT20-05 accounted for 195 of 261 fewer FP and all three net extra
switches. Changing a box can change evaluator assignments even when the
tracker emits exactly the same IDs. Distractor removal can also change,
so a reduction in FP need not equal the increase in TP.

Changing the detector on the same seven MOT17 scenes weakened the gains.
With [SDP](results/sdp.json), combined FP fell from 2,118 to 2,114 and
TP rose by six, but MOT17-04 lost a match. [DPM](results/dpm.json) FP
increased from 8,088 to 8,101 and pooled IDF1 fell. OC-SORT recorded
1,260 and 2,789 FP respectively. These 25 streams represent 11 distinct
scenes, all public training data seen in earlier work. There is no
blind test or industrial footage here.

## What changed at each frame?

1. **Uncertainty.** A [ridge logistic model](train_risk.py) estimates
   the chance an emitted row is a CLEAR FP, conditional on being scored.
   [Fifteen features](risk.py) describe detector confidence, recent
   history, geometry, crowding and measurement disagreement. We trained
   on MOT17-02/04/10/13 FRCNN and MOT20-01/02/03, excluding the scored
   scene from both fitting and calibration even for SDP and DPM. Inner
   held-video logits train a second logistic calibration. Other scenes
   use the seven-video fit. On the [development folds](results/risk_cv.json)
   only 72 of 153 scored rows at or above 0.90 were FP. Rejecting
   them would also remove 81 matches before reassignment. The extreme
   probabilities were overconfident.
2. **Adaptive motion.** [Three predictions](adaptive.py) compete per
   axis using past error with a quarter-second half-life. They use the
   last centre, local velocity and shared median velocity. Isolated
   observations can receive a bounded correction. Gaps reset this state.
3. **Physical constraints.** [Image geometry](perspective.py) uses
   intact peers to infer a missing span at one boundary in the scored
   profile. The dense profile constrains the visible extent using a
   nominal steady-state estimate of edge correlation. These choices
   reflect earlier observations of annotation conventions. They do
   not estimate physical distance. The separate [conveyor trial](ENCODER.md)
   gives both trackers the same simulated belt displacement and checks
   against a constant-speed control. The [sensor fault follow-up](ENCODER_GUARD.md)
   found that bounded corrections helped stale signals but cost one FP
   compared with camera-only Covryn on eight synthetic scenes.

Only the rejection control drops reports. After seeing development
errors from rejection, we tested a [combined policy](forecast.py) that
leaves the original estimate below 0.01 risk. At or above 0.01 it uses
the projection if that changed the box, otherwise adaptive motion.
All policies use only the current frame and earlier observations and
leave the internal tracker untouched. The risk fit excludes the scored
scene, but design choices use development results. These are exploratory
comparisons. We have no evidence that the cutoffs generalize.

## What could a second check actually see?

A [retrospective analysis](oracle.py) of the seven development videos
found 634 of 1,484 FRCNN FP and 1,260 of 2,653 MOT20 FP **between
successful matches of the same track**. Only 128 and 114 FP were on
tracks with no matches at all. A pooled threshold on the reported score
could remove zero FP while preserving all original hits in either group.

Even choosing a different interpolation weight for every FP would give
only 241 and 784 boxes any annotated pedestrian at IoU ≥ 0.5. Choosing
either the measured or filtered endpoint already covers 240 and 773.
The [diagnostic](results/oracle.json) checks each quadratic interval of
the overlap inequality, allows duplicate claims, holds the evaluated
row set fixed and assumes every original hit survives. It describes
only that line segment in box space. Shape changes, a new detector or
a different assignment can produce different results.

A separate [shortlist experiment](budget.py) asks which baseline FP
would reach an independent image verifier. Every N observed rows earn
one query. Spend it on the highest-risk current rows, carrying only
the fractional budget forward. An ignored row consumes a query too.
A random ranking within each frame gives the expected FP column.
The shortlist **does not remove anything**.

| Input | Budget | Queries | FP reached | Expected FP at random | Correct matches in shortlist |
| --- | ---: | ---: | ---: | ---: | ---: |
| FRCNN | 5% | 3,179 | 459 | 85.5 | 2,544 |
| FRCNN | 10% | 6,360 | 867 | 171.8 | 4,946 |
| FRCNN | 20% | 12,725 | 1,337 | 343.2 | 9,613 |
| MOT20 | 5% | 32,829 | 2,819 | 227.1 | 28,913 |
| MOT20 | 10% | 65,661 | 3,540 | 454.7 | 59,600 |
| MOT20 | 20% | 131,323 | 4,177 | 908.9 | 120,680 |

The [live quotas](results/budget.json) differ from the retrospective
`review` field in each camera report. Ranking a whole recording after
it ends and reviewing the top 5% per stream, rounded up, surfaces
678 FRCNN and 2,997 MOT20 FP. That ranking uses future scores.

**Next falsifiable test.** Start with a separately labelled camera and
an independent check of the current image crop. Under fixed assignments,
to beat OC-SORT from the merged baseline at a 10% query budget on these
inputs, the verifier would have to remove 840 of the 867 flagged FRCNN
errors and 2,117 of 3,540 flagged MOT20 errors without losing a single
correct match. On DPM even the 20% shortlist only reached 2,191 of the
5,300 needed. These calculations describe the opportunity before
reassignment. Any actual suppression policy needs a fresh TrackEval run,
the same continuity checks and a measured latency budget.

## Reproduce

From the repo root, use the [pinned source build, public labels and
thread settings](../VIDEO.md#reproduce-from-the-source-tree) and the
[additional MOT17 detectors](../EVIDENCE.md#reproduce). The archives
pin source detections, annotations, metadata, original output and
OC-SORT revision. Scored inputs use shared motion. DPM margins use
the same sigmoid conversion for both trackers. MOT20 uses dense
tracking and equal weights. The runner verifies original output
hashes and reuses the matching archived reference scores.
Exact hashes depend on the platform and numeric libraries.

```sh
set -eu
python -m unittest discover -s benchmarks/mot -t .
cache=benchmark-output/trials
ref=benchmarks/mot/trials/results
python -m benchmarks.mot.trials.streams
python -m benchmarks.mot.trials.labels
python -m benchmarks.mot.trials.train_risk --cache "$cache" --output "$cache"
cmp "$cache/risk_models.json" "$ref/risk_models.json"
cmp "$cache/risk_cv.json" "$ref/risk_cv.json"
python -m benchmarks.mot.trials.oracle
cmp "$cache/oracle.json" "$ref/oracle.json"
for group in frcnn dense sdp dpm; do
  python -m benchmarks.mot.trials.experiment --group "$group"
  cmp "$cache/$group.json" "$ref/$group.json"
done
python -m benchmarks.mot.trials.budget
cmp "$cache/budget.json" "$ref/budget.json"
```

The [runner](experiment.py) always reads the archived risk models.
The training command independently rebuilds them. Add
`--method joint --check` to enforce the local criteria or
`--method joint --require-win` for the combined test. Both should exit
nonzero after writing the current results. The reports also list
failures relative to the earlier observed experiment. The [conveyor
commands](ENCODER.md#reproduce) run separately without MOT footage.
