# Can a second look at weak detections help on a working site?

**Keep the existing tracker.** The combined experiment recovered 473 additional
labelled appearances while keeping all 6,656 previous matches. But it reported
682 false boxes against standard OC-SORT's 126. It reached 55.57% recall,
below the 67% target. Tracks broke six more times than with unchanged Covryn.
These changes stay in the benchmark.

## What we tested

We used 9,000 construction frames and 1,147 baggage-conveyor frames that we
had not previously used for tracker development. One box in one frame counts
as one report. Fifty false reports can come from the same machine. These
numbers do not measure production counts or unique false alarms.

All eight methods received the same 19,497 YOLOX-Nano detections. We
[froze the predictions and decision rules](https://github.com/Abinavmoto/Covryn/commit/a481a5f1ad0db7b9403c11d1dfc0a3d25a41eb15)
before measuring against labels. We reviewed the baggage annotations when
selecting the interval. A later visible bag lacks a label. Neither the
detector nor the trackers received the annotations during replay.

**Zero lookahead.** Each update uses the current frame and earlier state. The
tracker never adds a prediction to fill an empty frame or revises a past
decision. We checked fresh 120-frame runs, then repeated all eight methods
with the last quarter of each primary clip removed. Earlier outputs matched
byte for byte. All 32 longer checks had active reports. Confirmation can
still delay the first output. We did not benchmark end-to-end latency.

## Results across 12,829 labelled appearances

| Method | False boxes ↓ | Matches ↑ | Recall ↑ | ID switches ↓ | Breaks ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard OC-SORT | 126 | 2,195 | 17.11% | 22 | 45 | 16.30 | 18.89 |
| ByteTrack | 544 | 5,216 | 40.66% | 5 | 20 | 46.23 | 36.94 |
| Covryn shared motion | 621 | 6,656 | 51.88% | 10 | 25 | 51.74 | 43.11 |
| Recover a weak box after a gap | 682 | 7,129 | 55.57% | 9 | 31 | 50.71 | 43.79 |
| Check score history alone | 621 | 6,656 | 51.88% | 10 | 25 | 51.74 | 43.11 |
| **Both together** | **682** | **7,129** | **55.57%** | **9** | **31** | **50.71** | **43.79** |
| Allow recovery without a gap | 680 | 7,110 | 55.42% | 9 | 31 | 50.57 | 43.66 |
| Stricter score history alone | 518 | 6,148 | 47.92% | 11 | 19 | 48.52 | 40.03 |

[Full TrackEval results](results.json) include MOTA, per-video scores, failed
checks, the separate person diagnostic and a comparison by object and
frame. Recall is the percentage of labelled appearances matched. CLEAR
uses at least 50% intersection over union. A break means an object was
matched, went unmatched and then matched again. IDF1 measures identity
consistency. HOTA balances detection and association. Only four truck
identities appear across the three construction clips.

The [BoostTrack++ adaptation](BOOST.md) raised a weak detection's association
score 21 times. Two went to a different ID or failed to reach the intended
one. One promotion can affect many later frames. One new ID covered retained
matches that had previously belonged to multiple IDs. The lower switch count
therefore cannot establish unchanged identity stability.

The [Frigate adaptation](TRUST.md) used the original detector scores to decide
whether to show a track. Its cautious version withheld zero primary reports.
Removing the shortcut for isolated boxes saved 103 false reports but lost
508 correct matches. We adapted two ideas inside Covryn. We did not measure
the full BoostTrack++ tracker or the Frigate application.

### Why does standard OC-SORT have so few false positives?

The [pinned implementation](https://github.com/noahcao/OC_SORT/blob/8462e7e729a93ccd3bd995c0a79a890336cb3a0b/trackers/ocsort_tracker/ocsort.py#L214-L326)
takes scores above 0.50 and normally requires a hit streak of three after
startup. Only 3,139 of the 19,497 inputs cleared that score. Even choosing
the best one-to-one matches with the labels, those unmodified boxes covered
2,873 appearances (22.39%). Including all scores raised that to 9,140
(71.24%). This calculation describes the available detector boxes. A tracker
that changes box geometry can produce different matches.

As a [follow-up control](controls.json), we enabled OC-SORT's own optional
BYTE pass. It reached 63.38% recall with 2,733 false boxes, four switches
and 97 breaks. This run helps explain the trade-off and was added after
scoring. It does not replace the standard baseline.

### Two distinct problems on the construction site

| Clip | Covryn FP → combined FP | Covryn matches → combined | OC-SORT FP | OC-SORT matches |
| --- | ---: | ---: | ---: | ---: |
| Truck 104154 | 213 → 274 | 104 → 105 | 38 | 0 |
| Truck 152129 | 346 → 346 | 1,383 → 1,402 | 68 | 677 |
| Trucks 134516 | 59 → 59 | 3,986 → 4,432 | 17 | 900 |
| Baggage | 3 → 3 | 1,183 → 1,190 | 3 | 618 |

The [post-test audit](errors.json) compared false reports to the original
truck and excavator labels. On 104154, every one of the 274 false truck
reports overlapped an excavator by at least 50%. There were 62 new false
frames and one removed. One track accounted for 59 of the 62. On 152129,
342 of 346 false reports overlapped a truck by 30% to under 50%. Their
median width was only 43% of the labelled truck width. Overlap alone
cannot tell us what the detector recognized.

**Next experiment.** On development footage, check the current image again
when a weak truck detection could extend an existing track. Test a verifier
that distinguishes the whole truck from a cab or excavator. Measure errors
by category before changing track admission. Keep the configuration fixed
for a new independently labelled site. No new data from these four videos
can serve as a fresh test of that idea.

### Did the old 67% survive?

We [reran the earlier four DanceTrack development clips](reference.json)
separately. The source reached 66.9948% recall, the combined version
67.0128%. False boxes fell from 2,145 to 2,096, switches from 347 to 336
and breaks from 594 to 590. But it lost 36 existing matches and gained 42.
One person's switch count increased. Standard OC-SORT had 846 false boxes
at 52.07% recall. The 67% figure belongs to that development set.

## Reproduce

Use the [source build and benchmark environment](../visual/adaptive/REPRODUCE.md#environment).
This code needs the source video profile. The public v0.1.0 wheel predates
it. Run from the repository root. Download the verified baseline files with
`python -m benchmarks.mot.setup_baselines`. Follow [DATA.md](DATA.md) for
sources, licences, selection, labels and detector commands. Keep the
original images and annotations local.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.mot.industrial
d=benchmarks/mot/industrial
o=benchmark-output/industrial
python -m unittest discover -s "$d" -t .
python -m "$m.replay"
cmp "$o/manifest.json" "$d/frozen.json"
python -m "$m.score" --earth data/earth --annotation data/project/ds0/ann/conveyor.mp4.json
python -m "$m.audit_fp" data/Data/DetectionTrackingAnnotations.zip
python -m "$m.controls"
for file in results errors controls
do
    cmp "$o/$file.json" "$d/$file.json"
done
```

For the optional development comparison, generate the
[DanceTrack development cache](../visual/movement/REPRODUCE.md) and run

```sh
python -m benchmarks.mot.industrial.reference --root data/dance/val --cache benchmark-output/movement/development
cmp benchmark-output/industrial/reference.json benchmarks/mot/industrial/reference.json
```

The [protocol](PROTOCOL.md) describes the decision. The [manifest](frozen.json)
contains hashes and activity counts. Changes to detector or prediction files
stop scoring. This is a local comparison on two domains. The selected bag
masks were generated with model assistance. Read the two domains separately
before using the aggregate to plan an industrial trial.
