# What happens when an ID returns?

**Keep the merged tracker defaults.** The new policy restored all **13**
remaining one-frame interruptions and preserved the previous **355** repairs
on MOT17. It beat OC-SORT on pooled false positives there. On seven previously
unused MOT15 sequences it lost on false positives on **all seven**, despite
higher recall on each. Most of the difference is in which observations get
reported after gaps.

The [protocol](PROTOCOL.md), [candidate](policy.py) and [output hashes](lock.json)
were committed in [dee18c7](https://github.com/Abinavmoto/Covryn/commit/dee18c79541efa373a2babf44ea546ade4503e4e)
before scoring MOT15. The experiment does not change the library. The
[earlier repair study](../repairs/README.md) explains the reference policies.

## Two separate comparisons

Each pair gets identical detector rows in the same order. Only the visual
variants also use pixels and additional models. OC-SORT is pinned to
[8462e7e](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b),
with BYTE disabled. The tables use full-sequence TrackEval pedestrian scores,
pooled before converting to percentages. FP counts false positive boxes.
Frag counts interruptions in matching. The narrower three-frame gap audit
below uses the exact person, frame and ID.

| Footage and method | FP ↓ | Matches ↑ | Recall % ↑ | ID switches ↓ | Frag ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MOT17 · OC-SORT | 879 | 55,310 | 49.25 | 463 | 785 | 54.40 | 46.97 |
| MOT17 · merged Covryn | 1,718 | 58,049 | 51.69 | 442 | 845 | 58.24 | 49.72 |
| MOT17 · previous disputed | 872 | 58,988 | 52.53 | 397 | 737 | 59.08 | 50.60 |
| MOT17 · aligned | **837** | **59,063** | **52.60** | **391** | **689** | **59.12** | **50.64** |
| MOT15 · OC-SORT | **2,307** | 8,939 | 60.77 | **359** | 709 | 42.77 | 32.82 |
| MOT15 · merged Covryn | 4,605 | 10,412 | 70.79 | 422 | 681 | 44.21 | 34.78 |
| MOT15 · previous disputed | 4,362 | 10,581 | 71.94 | 425 | **607** | 45.22 | 35.24 |
| MOT15 · aligned | 4,267 | **10,591** | **72.00** | 427 | 611 | **45.42** | **35.34** |

[Development scores, hashes and audits](results/frcnn.json) cover 112,297
person-frames with Faster R-CNN. [Validation scores, hashes and audits](results/mot15.json)
cover 14,709 with public ACF. Both detector and scene distribution change.
The validation set is public training footage held out from policy development.
The seven clips represent four source families. This is a small pedestrian
study with no industrial footage or official leaderboard standing.

| Video | Aligned FP | OC-SORT FP | Extra matches | Change in ID switches | Exact repairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOT17-02 | 82 | 96 | +537 | +3 | 41/41 |
| MOT17-04 | 2 | 8 | +723 | −9 | 108/108 |
| MOT17-05 | 27 | 38 | +495 | +4 | 31/31 |
| MOT17-09 | 9 | 7 | +266 | −1 | 1/1 |
| MOT17-10 | 331 | 342 | +605 | −37 | 98/98 |
| MOT17-11 | 41 | 78 | +427 | −14 | 34/34 |
| MOT17-13 | 345 | 310 | +700 | −18 | 55/55 |
| ETH-Bahnhof | 2,382 | 1,398 | +700 | +2 | 4/13 |
| ETH-Sunnyday | 144 | 73 | +327 | +10 | 2/2 |
| KITTI-13 | 323 | 102 | +96 | +36 | 0/2 |
| KITTI-17 | 58 | 28 | +64 | +9 | 1/1 |
| PETS09-S2L1 | 1,077 | 583 | +330 | −3 | 6/13 |
| TUD-Campus | 42 | 21 | +63 | +4 | — |
| TUD-Stadtmitte | 241 | 102 | +72 | +10 | 1/4 |

Changes are aligned minus OC-SORT. Only three development scenes (04, 10,
11) pass every video-level check against OC-SORT. None passes on validation.
An entry of — means there were no qualifying reference gaps.

## Did we preserve the same people?

All 13 development interruptions were vetoed observations. The new rule
separates admission from later visual disagreement. It can keep an admitted
ID through a weak crop, then pause after sustained rejection. The [code](policy.py)
also shifts uncertain boxes if two consecutive crops and the raw measurement
agree about direction. Forecasts translate the last observed size after the
existing motion checks, with the prior width margin. They expire within 0.2 s.

* **MOT17.** The new policy matched the original ID on the original person
  before, during and after all 368 gaps. Zero new isolated losses appeared
  against either merged or disputed. Across the entire set, 1,537 gained
  matches hid **523 lost matches** versus merged. Four other person-frames
  changed ID. Thirteen people had more switches and 23 had more fragmentations.
  Against the previous disputed variant, video 10 had five more switches,
  and 05 lost one match.
* **MOT15.** Only **14/35** comparable triplets passed. One majority gap
  became longer. All 20 additional disputed centers still had the expected
  box ID, but horizontal widening reduced overlap with the label below 0.5.
  Two other isolated losses relative to disputed involved forecasts.
  The net gain of 179 matches over merged comprised 300 gains and **121
  losses**, with 31 changed IDs among retained matches. PETS09-S2L1 and
  TUD-Stadtmitte lost recall against merged.

The following frame is used only to grade a repair. A missing flank fails.
We also regenerated every output from images one frame at a time on all 2,884
validation frames. The [live check](live.py) matched the cached replay byte for
byte for all ten methods including controls. There is no real-time claim.

## Which mechanisms helped?

| Policy | MOT17 FP | MOT17 matches | MOT17 switches | MOT15 FP | MOT15 matches | MOT15 switches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Keep admission until a missing observation | 928 | 59,045 | 387 | 4,273 | 10,586 | 426 |
| Require additional support in crowds | 899 | 59,030 | 384 | 4,201 | 10,582 | 425 |
| Allow sustained vetoes | 868 | 59,031 | 386 | 4,273 | 10,586 | 426 |
| Aligned observations alone | 793 | 57,904 | 391 | 4,151 | 10,423 | 426 |
| Aligned with forecasts, locked primary | 837 | 59,063 | 391 | 4,267 | 10,591 | 427 |

Without forecasts, MOT17 loses 145 matches to merged Covryn. The primary
emitted 1,243 forecasts there (1,160 matched, 43 FP, 40 ignored) and 284
on MOT15 (168 matched, 116 FP). Forecast row matches and net gains can
differ because the evaluator reassigns boxes.

## After scoring, where did validation fail?

These follow-ups used the same footage after viewing scores. They cannot
replace the locked evaluation or establish performance on another camera.

**Report selection.** We replayed the upstream tracker, checked each output
against the lock, and [paired reports by source frame and original detector
box](partition.py). Coordinates rounded to five decimal places were unique
within each frame. The [partition](results/partition.json) accounts for
every FP and match, including independent CLEAR outcomes on shared rows.

| Source | Aligned FP | OC-SORT FP | Aligned matches | OC-SORT matches |
| --- | ---: | ---: | ---: | ---: |
| Same input detection reported by both | 2,274 | 2,174 | 8,745 | 8,845 |
| Input reported by only one method | 1,877 | 133 | 1,678 | 94 |
| Forecast | 116 | 0 | 168 | 0 |

Of 1,960 excess FP, 1,744 came from the net difference on unshared reports.
After an interruption, OC-SORT withheld 2,777 observations during its first
two matched updates. Aligned reported them. Those comprised **1,402 FP and 1,375
matches** for aligned. Blindly copying the delay puts those matches at risk.

The prior risk model averaged 9.60% predicted risk on merged MOT15 observations
against 30.67% actual FP. Only six of 15,017 observed reports scored below 0.5
after the fixed margin conversion. The visual budget reached 1,852 of 4,605
original FP. A useful next test is to redirect part of the same crop budget
to a returning ID's first measurement and verify its location immediately.
Use fresh footage to judge that change.

**Box width.** [Removing only interior widening](results/width.json) on both
sets restored 34/35 validation triplets but left a broken flank and created
24 isolated losses against disputed. FP rose to 4,288. Development FP rose
to 891 even though 368/368 original triplets remained intact.

**Detector sensitivity.** We replaced ACF with full-frame YOLOX-Nano at
confidence 0.1 and shared its 39,980 person detections across both trackers.
The [diagnostic](results/sensitivity.json) still favored OC-SORT on FP on
all seven sequences (2,364 vs 4,347) and pooled switches (127 vs 186).
Aligned retained higher recall (81.97% vs 74.34%). YOLOX also supplies one
crop verifier, so the two sources of evidence are correlated.

## Reproduce

Start with the [visual benchmark environment, models, pinned baselines and
MOT17 FRCNN feature caches](../README.md#reproduce). Obtain the original
[2DMOT2015.zip](https://motchallenge.net/data/2DMOT2015.zip) and extract it
under `data/`. See [MOT15 terms and sequence credits](https://motchallenge.net/data/MOT15/).
The research uses MOTChallenge, ETH (Ess et al.), KITTI (Geiger et al.),
PETS (Ferryman et al.) and TUD (Andriluka et al.). No images, trajectory
files, annotations or weights are distributed here. The archive lacks
`seqinfo.ini`. The input script creates it from the published sequence table.
The index digest in [mot15.json](mot15.json) covers the last 4,000,000 ZIP
bytes. Each JPEG digest covers one sequence in frame order.

Against 8,527 earlier MOT17 and MOT20 images, none of the 2,884 validation
JPEG hashes matched. The maximum centered grayscale thumbnail correlation
across all pairs was 0.851 (OpenCV reduced grayscale decode by 8, then area
resize to 16 × 10). This screen cannot exclude cropped duplicates or exposure
during detector pretraining.

Run from the repository root on the pinned Linux environment. Floating-point
differences on other platforms may invalidate exact array hashes.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
out=benchmark-output/holdout
ref=benchmarks/mot/visual/holdout/results
mod=benchmarks.mot.visual.holdout
python -m unittest discover -s benchmarks/mot -t .
python -m "$mod.inputs"
for g in frcnn mot15; do
  python -m "$mod.replay" --group "$g" --workers 3
  python -m "$mod.score" --group "$g" --workers 3
  cmp "$out/$g.json" "$ref/$g.json"
done
python -m "$mod.live"
python -m "$mod.partition"
python -m "$mod.width" --workers 3
python -m "$mod.sensitivity" --workers 3
for g in partition width sensitivity; do
  cmp "$out/$g.json" "$ref/$g.json"
done
```

Run `python -m benchmarks.mot.visual.holdout.score --group mot15 --require-win`
to enforce the criteria. Both groups correctly exit nonzero with this flag.
