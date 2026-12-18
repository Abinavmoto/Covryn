# Which false positives survive a second look?

**Keep the current tracker.** On three new pedestrian datasets, the combined
policy found more people per frame and made fewer ID switches than OC-SORT
in each pooled comparison. It also reported **more false positives on all
three**. Against current Covryn it reduced false positives but lost recall
on 16 of 17 videos. No change to the package or its defaults is proposed.

[Before scoring](https://github.com/Abinavmoto/Covryn/commit/c6236a5e1650e06d65e2399dfca4a5b524497fa5)
we fixed the [protocol](PROTOCOL.md), [policy](policy.py), [model](calibration.json)
and [trajectory hashes](lock.json). Both trackers saw the same 61,729
full-frame YOLOX-Nano person detections across 5,265 frames. The experimental
pipeline additionally examined 20,483 confirmed observations with crops.
There is no claim of equal compute, real-time performance or official rankings.

## Unseen videos

[OC-SORT](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b)
uses its standard 0.50 threshold with BYTE off. Matches are true positive
person-frames. Frag counts CLEAR fragmentations. Percentages use pooled
TrackEval results within each dataset. Each link includes all nine methods,
individual clips, failed checks and counts of affected people.

| Dataset | Method | FP ↓ | Matches ↑ | Recall % ↑ | ID switches ↓ | Frag ↓ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [KITTI](results/kitti.json) | OC-SORT | 398 | 2,333 | 26.09 | 68 | 225 | 33.56 | 21.54 |
| | Current Covryn | 863 | 3,365 | 37.63 | 106 | 245 | 43.02 | 27.74 |
| | Combined | 467 | 2,690 | 30.08 | 64 | 171 | 39.74 | 25.24 |
| [PersonPath22](results/person.json) | OC-SORT | 155 | 2,858 | 18.52 | 111 | 222 | 24.44 | 21.78 |
| | Current Covryn | 650 | 3,910 | 25.34 | 166 | 258 | 29.19 | 24.78 |
| | Combined | 231 | 3,271 | 21.20 | 110 | 192 | 26.44 | 22.44 |
| [DanceTrack](results/dance.json) | OC-SORT | 396 | 6,161 | 25.82 | 174 | 501 | 21.71 | 19.16 |
| | Current Covryn | 1,065 | 10,228 | 42.87 | 180 | 382 | 36.21 | 28.82 |
| | Combined | 636 | 8,475 | 35.52 | 142 | 327 | 32.48 | 26.18 |

**Only two clips passed all six per-video checks against OC-SORT.**
On KITTI 0011 both trackers had zero matches. On PersonPath22 00006 the
candidate had 5 vs 10 FP, 332 vs 285 matches and 7 vs 8 switches.
KITTI 0002 tied at zero FP, so a strict FP improvement there is impossible.
The candidate lowered FP on 4/17, preserved or improved recall on 16/17
and held or reduced switches on 12/17. The strict pooled FP test fails
even without the zero-FP tie. KITTI 0019 supplies 65.7% of its evaluated
person-frames. The one-switch advantage on PersonPath22 is small.

The paired audit compared the same people and timestamps with current
Covryn. New matches cannot make up for dropping earlier matches.

| Dataset | Lost | Gained | Retained with a different ID | Isolated one-frame losses |
| --- | ---: | ---: | ---: | ---: |
| KITTI | 722 | 47 | 6 | 5 |
| PersonPath22 | 700 | 61 | 4 | 5 |
| DanceTrack | 1,967 | 214 | 7 | 7 |

The [earlier 368 repairs](../holdout/README.md) measured MOT17 with other
detector inputs. The new losses above concern different cameras and YOLOX.

## What each experiment contributed

**Immediate returns.** A gap means at least one frame without a confirmed
observation for that ID. The exception can admit an ID immediately on
reappearance. Compare with the identical policy without that exception.
The last three columns include effects on later decisions and forecasts.

| Dataset | Accepted / possible | Matched / false / ignored on return | Δ matches | Δ FP | Δ switches |
| --- | ---: | ---: | ---: | ---: | ---: |
| KITTI | 36 / 94 | 24 / 12 / 0 | +48 | +25 | +1 |
| PersonPath22 | 31 / 66 | 26 / 3 / 2 | +64 | +7 | +5 |
| DanceTrack | 122 / 166 | 77 / 45 / 0 | +286 | +116 | +9 |

The exception recovered matches at a cost on every dataset. The two crop
votes offer little separation on DanceTrack. The original returns included 61 false
and 105 matched observations. After verification and box correction there
were 45 false and 77 matched returns. CLEAR can reassign individual matches.

**Did the same person return?** A post-hoc audit compared the annotated
person matched to the same tracker ID at the last observed frame before
each gap and the first observed frame afterwards. It uses the combined
outputs at both endpoints. Predictions inside the gap cannot prove identity.
When the earlier observation was withheld, unmatched or ignored, identity
remains unknown. Each row partitions the matched returns above.

| Dataset | Same person | Different person | Earlier identity unknown |
| --- | ---: | ---: | ---: |
| KITTI | 15 | 1 | 8 |
| PersonPath22 | 12 | 3 | 11 |
| DanceTrack | 33 | 5 | 39 |

The return rule checks whether a person is present. The nine mismatches
show why that evidence alone cannot establish who returned. These counts
compare the same tracker ID across a gap. CLEAR switches count a change in
the tracker ID associated with a ground-truth person, a different question.

**Confidence calibration.** On the unchanged Covryn reports, compare
false-positive ranking (average precision, higher is better) and probability
error (Brier, lower is better). The reference is the earlier risk model.
The JSON also includes one minus raw detector confidence. This estimates
the error risk of a tracker report, without fitting a new detector.

| Dataset | AP before → after | Brier before → after | Mean predicted vs actual FP rate |
| --- | ---: | ---: | ---: |
| KITTI | .393 → .450 | .1469 → .1455 | 18.48% vs 20.41% |
| PersonPath22 | .222 → .482 | .1429 → .0983 | 13.70% vs 14.25% |
| DanceTrack | .216 → .143 | .0843 → .0926 | 2.90% vs 9.43% |

Brier improved on just two KITTI clips and all seven PersonPath22 clips.
The DanceTrack risk estimate was overconfident. Applying the 0.50 risk
cutoff alone reduced matches versus current Covryn in all three groups.

**Box correction.** Applying only the width adjustment to current Covryn
cut FP by 26, 11 and 65 and added 34, 14 and 65 net matches respectively.
It still lost 6, 10 and 1 individual matches and added one KITTI switch.
The small net gains therefore fail the preservation requirement.

## Where to look next

This [diagnosis](diagnose.py) was added after scoring. It reads the frozen
predictions without changing the decision rules. An observation is consecutive
if the underlying tracker also observed that ID on the previous frame,
even if the reporting policy hid that row. The last two columns are a
separate partition by overlap with evaluated annotations.

| Dataset | Combined FP | Consecutive | Return | Forecast | Best IoU in [0.30, 0.50) | Of those, overlap ≥ 0.30 with a missed person |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [KITTI](results/kitti_diagnosis.json) | 467 | 449 | 12 | 6 | 290 | 284 |
| [PersonPath22](results/person_diagnosis.json) | 231 | 219 | 3 | 9 | 188 | 188 |
| [DanceTrack](results/dance_diagnosis.json) | 636 | 538 | 45 | 53 | 487 | 367 |

Many false boxes are close to a missed annotation. Several boxes can be
close to the same person, so these counts are **not** recoverable matches.
A useful next experiment is to estimate center and scale corrections for
ongoing tracks using the current crop and past motion. Check competing
tracks before moving a box. Reserve different videos for that test.

On [MOT15 development](results/dev.json), combined beat OC-SORT on pooled
FP (1,788 vs 2,364), matches (10,980 vs 10,935) and switches (117 vs 127).
There, [1,184 of 1,788 FP](results/dev_diagnosis.json) had zero overlap
with evaluated people. On DanceTrack none did. That difference limits
what a verifier trained to reject background can achieve here.

## Checks and reproduction

The stream uses no future images or revisions. A cold start with just the
first 20 images of every clip reproduced all six intermediate arrays, three
risk columns and nine serialized outputs byte for byte. This tests 340 new
frames and 140 development frames. It cannot prove behavior on all inputs.
Holding reports until evidence accumulates reduces recall even with zero
lookahead.

Use the [visual benchmark environment](../README.md#reproduce), pinned
baseline checkout and model files. We used Linux x86-64, CPython 3.12,
NumPy 2.3.5, SciPy 1.16.3, TrackEval 1.3.0, OpenCV 4.11 and ONNX Runtime
1.23.2. A different decoder or numerical stack may break exact hashes.
Follow the publishers' data terms. No original images, annotations or
trajectory files are distributed.

* For [KITTI tracking](https://www.cvlibs.net/datasets/kitti/eval_tracking.php)
  extract the left color and label archives to a shared `data/kitti/training`.
* For [PersonPath22](https://github.com/amazon-science/tracking-dataset)
  use the first seven video files and amodal labels as described in
  [personpath.py](personpath.py). Observe the noncommercial license.
* For [DanceTrack](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
  extract `val.zip` under `data/dance`. The sequences use eight-digit JPEG names.
* For development and optional refitting, reproduce the
  [MOT15 sensitivity control](../holdout/README.md#reproduce) first.
  The three new groups can use the checked-in coefficients directly.

Run at the repository root with prepared data and models.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=benchmarks.mot.visual.returning
d=benchmarks/mot/visual/returning
o=benchmark-output/returning
python -m unittest discover -s benchmarks/mot -t .
python -m "$m.kitti" --source data/kitti/training --out data/kitti/local
python -m "$m.personpath" --videos data/person/videos \
    --annotations data/person/anno_amodal_2022 --out data/person/local
for item in kitti:data/kitti/local person:data/person/local/train dance:data/dance/val dev:data/2DMOT2015/train
do
    g=${item%:*}
    root=${item#*:}
    if [ "$g" = dev ]; then
        python -m "$m.extract" --root "$root"
        python -m "$m.calibrate" --root "$root" --out "$o/refit.json"
        cmp "$o/refit.json" "$d/calibration.json"
    else
        python -m "$m.extract" --root "$root" --spec "$d/$g.json" --out "$o/$g"
    fi
    python -m "$m.replay" --group "$g" --workers 3
    python -m "$m.prefix" --group "$g" --root "$root" --frames 20 --workers 3
    python -m "$m.score" --group "$g" --root "$root" --workers 3
    python -m "$m.diagnose" --group "$g" --root "$root"
    cmp "$o/$g.json" "$d/results/$g.json"
    cmp "$o/${g}_diagnosis.json" "$d/results/${g}_diagnosis.json"
done
```

Add `--require-win` to the scoring command to enforce promotion. It exits
nonzero for all four groups, including development.
