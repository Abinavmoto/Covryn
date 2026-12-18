# Can a second look at the current frame reduce false positives?

**Keep the merged tracker.** On the seven MOT17 training videos, an
exploratory majority vote beat default OC-SORT on pooled false positives
(FP), matches, switches, HOTA and IDF1. It also lost 1,685 matches versus
merged Covryn and caused more interruptions on every video. The
[transfer check](#transfer-check) spared all 11,935 matched person-frames
and their IDs on three videos, but removed only two FP. Both came from
one scene.

The [follow-up repair experiment](repairs/README.md) tests which disputed
boxes can be corrected and audits all 355 isolated losses by person and ID.

The [return verification study](returning/README.md) compares calibrated
risk, crop evidence and box correction with OC-SORT on 17 new videos.

The [adaptive localization experiment](adaptive/README.md) isolates the
effect of changing box coordinates on 14 additional videos.

## Experiment

We used **8,527 original JPEGs** from seven Faster R-CNN streams in
MOT17 and the complete MOT20-01 and MOT20-02 streams. The first group
covers all seven MOT17 training scenes. The latter two are separate
dense-camera checks. Do not extrapolate these to all of MOT20.
All scenes are public training data seen in prior tracker work.
There is no factory footage, blind test set or official leaderboard result.

Each tracker received the same public detections in source order.
Covryn used [shared motion or the dense equal-weight profile](../IDENTITY.md).
The comparison uses standard OC-SORT with BYTE disabled. The new visual
variants additionally read image pixels and some run two extra COCO models.
They have a higher input and compute budget than the detector-only reference.
We never add a new detection or let a veto alter the internal tracker.

For each complete group, require fewer pooled FP and switches than
OC-SORT with at least its recall, HOTA and IDF1. Also require fewer
pooled FP than merged Covryn, no lower pooled HOTA or IDF1, and **on every
video**, no fewer matches, no more switches or interruptions and no
lower IDF1. The [checks](compare.py) use unrounded metrics. A
fragmentation (Frag) is an interruption even when the old ID returns.
One FP is one frame-level report. It need not correspond to an
invented person or an incorrect count.

## What we reused from OC-SORT

We read and executed the [pinned upstream update path](https://github.com/noahcao/OC_SORT/blob/8462e7e729a93ccd3bd995c0a79a890336cb3a0b/trackers/ocsort_tracker/ocsort.py#L198-L332)
through the existing [verified loader](../baselines.py). It rejects
scores at or below 0.5 in this configuration, associates observations
with predictions using motion and overlap, then gives unmatched
detections another chance against the last observed boxes. Its ordinary
update reports a current measurement when available. After startup a
track needs a hit streak to be reported. A new track starts at zero
hits, so a birth after startup typically needs three **subsequent**
matches. A gap can reset this streak. Our causal experiments use
`update()`, never the separate public-detection replay entry point.

The [control](ocsort_control.py) runs the upstream algorithm unchanged. Default
output hashes reproduced for all seven videos. Lowering `min_hits`
also shortens the startup exception. There were five default-only
rows in frames 1–3. All 59,991 shared rows had identical coordinates
and identical TP, FP or ignored status. The relaxed setting added
2,868 rows after startup, including 2,130 matches, 686 FP and 52
ignored reports. [Raw control results](results/ocsort_control.json).

| MOT17 FRCNN | FP | TP | Switches | Frag | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT default, 3 hits | 879 | 55,310 | 463 | 785 | 54.400 | 46.973 |
| OC-SORT, 1 hit | 1,564 | 57,437 | 751 | 1,027 | 54.673 | 47.435 |
| Covryn merged | 1,718 | 58,049 | 442 | 845 | 58.236 | 49.717 |
| Covryn, require three consecutive reports after startup | 1,153 | 56,351 | 335 | 641 | 57.774 | 49.222 |

The 685 extra FP isolate the effect of this setting **within OC-SORT**.
They cannot be attributed to the same mechanism in Covryn. Our streak
control counts consecutive confirmed observations, including the first,
and exempts the first three frames. It does not replicate upstream birth
semantics.

## What one update can see

[Online](online.py) accepts one BGR frame and current detections.
It advances Covryn, obtains exact row links and scores each confirmed
observation with the [earlier scene-excluded risk model](../trials/README.md).
Each five observations earn one query. Only the fractional credit carries
forward. On this frame, query the highest-risk rows, breaking ties by
input order. No probabilities from later frames enter the selection.
All five checks get the same shortlist. An abstention cannot veto.
The 20% cap covers unique rows, not detector calls, pixels or elapsed time.

* [Appearance](continuity.py) compares two-band colour and gradient
  histograms to a recent same-ID template. Below 0.55 indicates a change.
  A template refresh requires at least 0.80 similarity.
* [Background reconstruction](ink.py) estimates the inside of the box
  from its sides. With similar surroundings, it checks whether unexplained
  contrast drops below both a quarter of a recent distinctive observation
  and 12 intensity levels. A true target behind a uniform obstruction can
  look just like a disappearance. Similar contrast can hide a swap.
* [HOG and NanoDet](semantic.py) use separate pedestrian models. HOG
  accepts a nonnegative SVM margin on either measured or filtered context.
  NanoDet looks for a person at confidence ≥ 0.10 and IoU ≥ 0.50 with
  the filtered target.
* [YOLOX-Nano](zoom.py) asks for a person at confidence ≥ 0.10 and
  IoU ≥ 0.30 around the raw detection. It rejects boxes that span cells.
  Both neural models reuse existing checksum-verified connectors. Each
  packs up to eight crops in a 416-square image from the **same frame**.
  Neighbouring crops can affect detector responses.

[Primary policies](policy.py) include one veto per visual check, a
three-model veto requiring unanimous HOG, NanoDet and YOLOX rejection,
and a probation rule applying that veto on only the first two observations
of a run after startup. The guarded rule requires unanimity, risk ≥ 0.5
and either a temporal contradiction or a repeated negative during
probation. Refinement moves a box one quarter toward a YOLOX proposal
when YOLOX confidence reaches 0.5 and NanoDet supports the filtered
target. Combined applies guarded rejection and refinement.

## Primary MOT17 results

[Full scores, hashes and failed checks](results/frcnn.json). The
[TrackEval configuration](../evaluate.py) uses pedestrian preprocessing,
CLEAR at 0.5 IoU and pooled sufficient statistics. All 12,725 queries
came from 63,642 emitted observations, including ignored boxes.

| Method | FP | TP | Switches | Frag | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT default | 879 | 55,310 | 463 | 785 | 54.400 | 46.973 |
| Covryn merged | 1,718 | 58,049 | 442 | 845 | 58.236 | 49.717 |
| Appearance | 1,718 | 58,049 | 442 | 845 | 58.236 | 49.717 |
| Background reconstruction | 1,718 | 58,049 | 442 | 845 | 58.236 | 49.717 |
| HOG | 421 | 52,125 | 283 | 1,372 | 55.939 | 48.028 |
| NanoDet | 1,201 | 57,072 | 422 | 1,192 | 58.006 | 49.484 |
| YOLOX | 909 | 56,689 | 377 | 1,163 | 57.981 | 49.485 |
| Unanimous veto | 1,310 | 57,622 | 427 | 990 | 58.218 | 49.674 |
| Probation | 1,522 | 57,965 | 430 | 838 | 58.291 | 49.744 |
| Guarded | 1,696 | 58,043 | 442 | 848 | 58.244 | 49.722 |
| Refinement | 1,673 | 58,092 | 450 | 864 | 58.269 | 49.699 |
| Combined | 1,651 | 58,086 | 450 | 867 | 58.276 | 49.704 |

The combined gain of 37 matches hid 85 gains and **48 lost person-frames**
affecting 31 individuals. Seven people experienced more switches.
Guarded rejection alone lost six matches across five people. Lower
switch counts can coincide with far more interruptions when a method
simply stops reporting difficult observations.

## Follow-up on confirmation

After inspecting the first MOT17 results, we tested two additional rules
without changing the crop models or thresholds. [Majority](confirm.py)
withholds a row only if at least two of HOG, NanoDet and YOLOX veto.
Entry always respects a YOLOX veto and also accepts a NanoDet veto
during probation. Unqueried observations and abstentions cannot cast
a negative vote. The [full results](results/frcnn_confirm.json) are
exploratory and reuse the primary footage.

| MOT17 FRCNN | FP | TP | Recall % | Switches | Frag | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 879 | 55,310 | 49.253 | 463 | 785 | 54.400 | 46.973 |
| Covryn merged | 1,718 | 58,049 | 51.692 | 442 | 845 | 58.236 | 49.717 |
| Majority | 810 | 56,364 | 50.192 | 374 | 1,248 | 57.891 | 49.404 |
| Entry | 874 | 56,622 | 50.422 | 371 | 1,160 | 57.979 | 49.476 |
| Majority with grace | 970 | 57,076 | 50.826 | 388 | 907 | 58.156 | 49.614 |

Both majority and entry recorded more TP than OC-SORT in all seven
videos. Majority had fewer FP in four, entry in three. Removing any
one video leaves majority ahead on total FP by at least ten. Entry's
five-FP advantage reverses without 02, 10 or 13. Against merged Covryn
both lost matches and increased interruptions on **every** video.

The [retrospective audit](interruptions.py) found 1,718 lost and 33
gained person-frames with majority. Of those losses, 355 were isolated
holes with the same ID reported immediately before and after. Looking
at the next frame is for diagnosis only. We then tested a third rule,
**grace**. It keeps a vetoed observation if the ID was present and
passed the raw majority rule on the preceding frame. An unqueried
observation counts as passing. It cannot chain exceptions. This
recovered 712 net matches and reduced interruptions by 341 versus
majority, but restored 160 FP. [Paired results](results/interruptions.json).

## Transfer check

We fitted two [logistic recalibrators](calibrate.py) to the selected fifth
of observations on MOT17-02, 04, 10 and 13. One uses the previous risk
logit. The other adds the five visual scores, proposal IoU and missing
feature flags. Fitting, imputation and scaling exclude 05, 09 and 11.
The earlier risk models also use MOT20 development labels, with each
scored scene excluded. The test cameras were held out of this fit but
already familiar from prior research.

In [2,430 scored queries](results/calibration.json) from 05, 09 and 11,
152 were FP. Ranking FP first improved average precision from 0.3618
to 0.3781 pooled, with a decline on 05. Probability quality worsened.
Brier score rose from 0.05265 to 0.05619 and log loss from 0.1925 to
0.2256. This diagnostic is conditional on being selected and scored.

We also tried a [strict cutoff](transfer.py) chosen before reading
these visual test results. Reject only above the highest score given
to any correct match in the four training videos. This empirical rule
comes with no guarantee on another camera. We then reran TrackEval.

| Three videos | FP | TP | Switches | Frag | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 123 | 11,178 | 79 | 140 | 55.029 | 47.073 |
| Covryn merged or risk alone | 234 | 11,935 | 81 | 162 | 60.921 | 51.473 |
| Risk with images | 232 | 11,935 | 81 | 162 | 60.925 | 51.475 |

The [two removed rows](results/transfer.json) were both on MOT17-11
(frames 846 and 856). At frame 846 there is a nearby pedestrian
annotation with about 38% visibility. A failed IoU match alone does
not establish that no one was present. All originally matched
person-frames kept the same tracker IDs. This small improvement
falls well short of the external target.

## Crowded scenes

The [first](results/MOT20-01.json) and [second](results/MOT20-02.json)
dense streams contain 429 and 2,782 frames respectively. The [01
follow-up](results/MOT20-01_confirm.json) and [02 follow-up](results/MOT20-02_confirm.json)
use the same rules. Each row is one complete video. The archived dense
OC-SORT comparison omitted fragmentation counts. Do not treat these
as zero.

| Video | Method | FP | TP | Switches | Frag | IDF1 | HOTA |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | OC-SORT | 42 | 10,724 | 77 | — | 57.207 | 50.642 |
| 01 | Covryn merged | 67 | 11,311 | 83 | 346 | 58.417 | 50.856 |
| 01 | Majority | 30 | 10,875 | 81 | 446 | 57.261 | 49.353 |
| 01 | Entry | 57 | 11,096 | 83 | 418 | 57.880 | 50.346 |
| 01 | Grace | 31 | 11,004 | 81 | 373 | 57.609 | 49.681 |
| 02 | OC-SORT | 268 | 77,517 | 496 | — | 48.326 | 43.639 |
| 02 | Covryn merged | 475 | 81,625 | 517 | 2,319 | 49.678 | 43.938 |
| 02 | Majority | 197 | 78,330 | 512 | 2,986 | 48.739 | 42.885 |
| 02 | Entry | 354 | 79,640 | 509 | 2,774 | 49.180 | 43.347 |
| 02 | Grace | 220 | 79,351 | 506 | 2,472 | 48.998 | 43.190 |

On both crowded videos majority recorded fewer FP and more matches than
OC-SORT, but more switches and lower HOTA. All three follow-ups lost
matches and increased interruptions relative to merged Covryn on both
videos. The earlier guarded veto left both dense streams unchanged.

## Cost and next experiment

On the first 100 frames of MOT17-09, [one-frame updates](online.py)
reproduced all 491 confirmed observations, risk scores and crop evidence
for 98 queries within absolute tolerance 1e-12. Running the entire
experimental stack took 92.8 ms median and 199.2 ms p99 per frame in
one run on a shared AMD EPYC 7763 CPU, single-threaded ONNX inference.
An earlier run before the additional confirmation masks measured
104.8 ms and 314.1 ms respectively. These are short runs under other
workloads. The timer includes tracking, selection, all five checks and
output policies. It excludes JPEG decoding, the original detector,
model loading and offline comparisons. The decision needs no future
frame. Compute time exceeds the 33.3 ms period of a 30 fps camera here.

The next experiment should separate poor localization from absence.
A crop detector can confirm a real person and still miss the annotated
extent. Freeze any new decision on different footage and test on a
new camera. Track losses of already matched IDs separately from new
track starts. Require the same checks before any library adoption.

## Reproduce

Use CPython 3.12 on Linux x86-64 and the [source build, label archives
and thread settings](../VIDEO.md#reproduce-from-the-source-tree).
Use the wheel built from this checkout. The [earlier risk
models](../trials/results/risk_models.json) are included. The commands
below assume the public detection, label and metadata files are already
extracted as in the linked guide. Use a clean virtual environment.

Review [MOT17](https://motchallenge.net/data/MOT17/) and
[MOT20](https://motchallenge.net/data/MOT20/) terms before obtaining
images. Credit the MOTChallenge authors and data providers. These
experiments use the public training sets for non-commercial research.
The optional [range downloader](download.py) uses curl, a pinned ZIP
directory and JPEG CRC checks. It fetches about 2.2 GB. Alternatively
extract the named sequences from the original archives. No source
images, raw tracks or pretrained weights are distributed here.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pip install . -r benchmarks/mot/requirements.txt opencv-python==4.11.0.86 onnxruntime==1.23.2
python -m benchmarks.mot.setup_baselines
python -m unittest discover -s benchmarks/mot -t .
python -m benchmarks.mot.visual.download MOT17
python -m benchmarks.mot.visual.download MOT20
python -m benchmarks.mot.trials.streams --group frcnn --group dense
python - <<'PY'
import json
from pathlib import Path
from benchmarks.mot.run import SEQUENCES
from benchmarks.mot.trials.forecast import RESULTS, predict
from benchmarks.mot.trials.streams import DEFAULT
from examples.connectors.nanodet import download_model
from examples.connectors.yolox import YOLOX_URL, YOLOX_SHA
models = json.loads((RESULTS / 'risk_models.json').read_bytes())
for group, names in [('frcnn', SEQUENCES), ('dense', ['MOT20-01', 'MOT20-02'])]:
    for name in names:
        predict(DEFAULT, group, name, models)
dest = Path('benchmark-output/visual/models')
if not (dest / 'nanodet.onnx').exists():
    download_model(dest / 'nanodet.onnx')
if not (dest / 'yolox_nano.onnx').exists():
    download_model(dest / 'yolox_nano.onnx', YOLOX_URL, YOLOX_SHA)
PY
python -m benchmarks.mot.visual.ocsort_control
python -m benchmarks.mot.visual.extract --images data/MOT17/train MOT17-{02,04,05,09,10,11,13}-FRCNN
python -m benchmarks.mot.visual.extract --images data/MOT20/train MOT20-01 MOT20-02
for g in frcnn MOT20-01 MOT20-02; do
  python -m benchmarks.mot.visual.compare --group "$g"
  python -m benchmarks.mot.visual.confirm --group "$g"
done
python -m benchmarks.mot.visual.calibrate
python -m benchmarks.mot.visual.transfer
python -m benchmarks.mot.visual.interruptions
python -m benchmarks.mot.visual.online --images data/MOT17/train
ref=benchmarks/mot/visual/results
out=benchmark-output/visual
cmp "$ref/ocsort_control.json" "$out/control/ocsort_control.json"
for r in frcnn MOT20-01 MOT20-02 frcnn_confirm MOT20-01_confirm MOT20-02_confirm calibration transfer interruptions; do
  cmp "$ref/$r.json" "$out/$r.json"
done
```

Run the commands in Bash for brace expansion. The
[YOLOX-Nano](../../../examples/connectors/yolox.py) and
[NanoDet](../../../examples/connectors/nanodet.py) adapters pin
upstream weights. HOG comes from the installed OpenCV package.
The recorded run used the headless OpenCV 4.11.0.86 build. Keep
one OpenCV build on the import path and verify that it has
`HOGDescriptor`. Exact hashes can depend on build and hardware.
The extractions and reference checks store their arrays locally.
For the release decision, run
`python -m benchmarks.mot.visual.confirm --group frcnn --require-win majority`.
Expect a nonzero exit on recall and interruptions after writing the scores.
