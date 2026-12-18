# Correcting disputed detections without waiting for another frame

**Keep the current tracker defaults.** A conservative correction restored all 355
one-frame gaps caused by the [earlier majority vote](../README.md) on MOT17.
It preserved every previously matched person-frame and its tracker ID.
A more aggressive policy recorded **872 false positives to OC-SORT’s 879**.
It passed the earlier per-video checks but lost 500 existing matches, changed
four matched IDs and left 13 other isolated gaps. No single policy met both
goals.

The [locked follow-up](../holdout/README.md) restores these 13 gaps on
development footage and tests the same policy on seven unused videos.
It fails the cross-camera comparison with OC-SORT.

## What counts as a repair?

For the same annotated person, the merged tracker matched ID *k* at frame *t*.
Majority voting lost that person at *t* and matched *k* at both adjacent frames.
The [audit](cohort.py) requires that exact ID at **all three frames**. Removing
a neighbor, stretching a gap or switching the ID cannot count as a repair.
Only this retrospective audit looks forward. No future observation enters
a [decision](policy.py) or revises an earlier output.

Of the 355 gaps, 306 involved tracks at least ten frames old. In 273 cases
HOG and one neural verifier rejected the crop while the other neural verifier
supported it. A single visual disagreement is weak evidence for terminating
an established trajectory. Even the prior grace rule restored 355/355, but
83 other misses then appeared as isolated holes within previously longer gaps.

## Seven MOT17 training videos

[Full results and output hashes](results/frcnn.json). All methods receive the
same public Faster R-CNN detections. Visual policies have an extra input and
compute budget. They reuse the [earlier study’s](../README.md) 12,725 selected
image crops from 63,642 confirmed observations. Standard OC-SORT uses only
the public detector stream. TrackEval computes pedestrian CLEAR, identity and
HOTA scores on full sequences. Recall uses 112,297 annotated person-frames.

| Method | FP ↓ | Matches ↑ | Recall % ↑ | Switches ↓ | Interruptions ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 879 | 55,310 | 49.253 | 463 | 785 | 54.400 | 46.973 |
| Merged Covryn | 1,718 | 58,049 | 51.692 | 442 | 845 | 58.236 | 49.717 |
| Earlier majority vote | 810 | 56,364 | 50.192 | 374 | 1,248 | 57.891 | 49.404 |
| Edge correction only | 1,692 | 58,075 | 51.716 | 442 | 845 | 58.260 | 49.794 |
| Cautious | 1,678 | 58,075 | 51.716 | 442 | 845 | 58.264 | 49.797 |
| Observed | 1,394 | 58,171 | 51.801 | 423 | 808 | 58.455 | 49.891 |
| Locked, observations only | 943 | 57,982 | 51.633 | 394 | 750 | 58.605 | 50.159 |
| Locked, with forecasts | 978 | 58,504 | 52.098 | 394 | 724 | 58.837 | 50.378 |
| Disputed, observations only | 817 | 57,843 | 51.509 | 397 | 775 | 58.605 | 50.149 |
| Disputed, with forecasts | 872 | 58,988 | 52.529 | 397 | 737 | 59.075 | 50.596 |

### What changed for each person?

Every new variant restored 355/355. The remaining isolated losses below are
different person-frames relative to the merged tracker. All were already
missing inside longer gaps under majority voting. A fragmentation includes
longer interruptions too. Numeric ID comparisons apply only to outputs
derived from the same tracker.

| Method | Other isolated losses | Matches gained | Matches lost | Retained matches with changed ID | People with more switches | People with more interruptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cautious | 0 | 26 | 0 | 0 | 0 | 0 |
| Observed | 1 | 275 | 153 | 4 | 4 | 12 |
| Locked, with forecasts | 0 | 887 | 432 | 4 | 12 | 23 |
| Disputed, with forecasts | 13 | 1,439 | 500 | 4 | 5 | 24 |

The disputed variant won on FP in four of seven scenes. Omitting MOT17-11
changes the remaining FP total to **831 versus 801**, reversing the result.
The recall margin over merged Covryn on both 10 and 13 was only three matches.
These scenes are familiar public training data. We explored geometry, gates
and forecast horizons on these videos, including a 540-combination screen
for the cautious veto. The risk model excludes the scored camera from its fit,
but these policy choices used evaluation results. Treat the differences as
exploratory. We have no blind or industrial evaluation here.

| Video | Disputed FP | OC-SORT FP | Match change vs merged | Switch change | Interruption change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 02 | 81 | 96 | +193 | −1 | −8 |
| 04 | 6 | 8 | +314 | 0 | −5 |
| 05 | 28 | 38 | +127 | −3 | −5 |
| 09 | 9 | 7 | +128 | 0 | −4 |
| 10 | 344 | 342 | +3 | −16 | −36 |
| 11 | 41 | 78 | +171 | −9 | −8 |
| 13 | 363 | 310 | +3 | −16 | −42 |

## One live update

* **Edge** extends an already offscreen filtered side by 4% of its span
  when the raw side is within 5% of the border and the aspect ratio suggests
  truncation. This moved 2,765 boxes and gained 26 matches. **Cautious**
  also withholds a report only after all three visual checks reject the same
  ID on two consecutive updates, with current detector confidence below 0.20
  and risk at least 0.20. It removed 14 additional FP. Missing evidence abstains.
* **Observed** estimates the missing width from nearby frame peers and
  measured displacement. It uses a 15% extension at touched sides. An ID
  stays admitted through consecutive observations. Starting or resuming
  requires a majority pass or risk below 0.60.
* **Locked** estimates the missing extent with a bounded aspect prior and
  can move a new center halfway toward a YOLOX proposal horizontally.
  Admission uses the original detector score, size, risk, overlap and two
  neural votes with exponential smoothing. It protects already admitted
  consecutive observations and repaired edges.
* **Disputed** recomputes the size and overlap evidence on repaired boxes.
  It keeps the first rejection following a pass. On further rejections or
  an unsupported entry it requires a sufficiently low smoothed error score.
  These scores are heuristics with pixel thresholds, not calibrated probabilities.

The [forecast experiment](forecast.py) keeps reports without detections
separate from observations. Locked extrapolates up to three missing frames.
Disputed uses up to 0.2 seconds of forward prediction from prior measurements
and compensates for common translation estimated from current peer motion.
Neither forecasts nor output corrections are fed back to association.
Predictions must never serve as detector evidence for a crossing event.

For disputed, TrackEval classified 1,244 predicted rows as 1,146 matches,
54 FP and 44 ignored. Removing predictions reduces matches by 1,145 and FP
by 55 because assignments can also change. **The observation-only result
falls 206 matches below merged Covryn.** The earlier comparison passes only
when forecasts count. The new [release check](experiment.py) additionally
requires preservation of the original matches and IDs, no individual increase
in switches or interruptions, complete triplets, no other isolated losses
and the merged-tracker checks without predictions.

## Transfer checks

The [first](results/MOT20-01.json) and [second](results/MOT20-02.json)
crowded videos use the existing unscored, visible-extent profile. Cautious
clips boxes and skips the score-based veto. Both forecast variants require
partial overlap suggesting occlusion on the first miss and allow at most
three frames. These two videos are only part of the MOT20 training set.

| Video | Method | FP | Matches | Switches | Interruptions | Restored |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 01 | OC-SORT | 42 | 10,724 | 77 | unavailable | — |
| 01 | Merged | 67 | 11,311 | 83 | 346 | — |
| 01 | Cautious | 63 | 11,315 | 83 | 346 | 76/76 |
| 01 | Disputed with forecasts | 48 | 11,505 | 82 | 299 | 76/76 |
| 02 | OC-SORT | 268 | 77,517 | 496 | unavailable | — |
| 02 | Merged | 475 | 81,625 | 517 | 2,319 | — |
| 02 | Cautious | 475 | 81,625 | 517 | 2,319 | 495/495 |
| 02 | Disputed with forecasts | 376 | 83,020 | 511 | 1,967 | 494/495 |

Switching detectors on the same MOT17 scenes broke the preservation result
even for the [edge correction alone](results/transfer.json). SDP gained 22
matches and lost four, with one more switch and six more interruptions.
DPM gained six and lost three. No additional visual checks were run for
these detector inputs. Freeze the policy before evaluating new cameras.

## Reproduce

Run the [visual benchmark setup and replay](../README.md#reproduce) first.
The two alternate detector streams additionally require the
[SDP and DPM inputs](../../EVIDENCE.md#reproduce) and
`python -m benchmarks.mot.trials.streams --group sdp --group dpm`.
Use the same source checkout, packages and thread limits. All footage,
model weights and individual trajectories stay local.

```sh
set -eu
python -m unittest discover -s benchmarks/mot -t .
out=benchmark-output/visual/repairs
ref=benchmarks/mot/visual/repairs/results
for g in frcnn MOT20-01 MOT20-02; do
  python -m benchmarks.mot.visual.repairs.experiment --group "$g"
  cmp "$out/$g.json" "$ref/$g.json"
done
python -m benchmarks.mot.visual.repairs.transfer
cmp "$out/transfer.json" "$ref/transfer.json"
for n in MOT17-10-FRCNN MOT17-13-FRCNN; do
  python -m benchmarks.mot.visual.repairs.online --images data/MOT17/train --name "$n"
done
```

The [online check](online.py) reproduced all seven outputs byte for byte on
the first 100 frames of each of 10 and 13, totaling 3,120 observations and
623 visual queries. Zero lookahead describes data dependencies. No real-time
deadline is claimed. To enforce promotion criteria run
`python -m benchmarks.mot.visual.repairs.experiment --group frcnn --require-win disputed`.
Expect a nonzero exit after scoring.
