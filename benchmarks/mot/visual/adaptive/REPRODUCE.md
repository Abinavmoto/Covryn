# Reproduce the adaptive localization experiment

Run at the repository root. See the [protocol](PROTOCOL.md) before using
the [results](README.md). All 38 clips are now observed research data.
Keep new method-selection work separate from a future blind evaluation.

## Environment

Use a clean Linux x86-64 environment with CPython 3.12, the Covryn wheel
built from this source, and the [visual benchmark setup](../README.md#reproduce).
The pinned [baseline adapters](../../setup_baselines.py) and checked
YOLOX-Nano and NanoDet weights in `benchmark-output/visual/models` are
required. The earlier risk and correction models are included in source.
The run used NumPy 2.3.5, SciPy 1.16.3, OpenCV 4.11.0, ONNX Runtime
1.23.2 and TrackEval 1.3.0. Different image decoders or floating-point
implementations may prevent byte-level reproduction. A failed lock or
digest check invalidates comparison to these files.

## New clips

Follow each publisher's access, license, credit and noncommercial research
terms. The repository includes model coefficients and evaluation statistics.
Obtain media, annotations and network weights separately.

* [DanceTrack, Sun et al.](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
  Extract the [four selected sequences](dance_new.json) of `val.zip`
  to `data/dance/val`, retaining their eight-digit JPEG names.
* [PersonPath22, Amazon Science](https://github.com/amazon-science/tracking-dataset)
  Extract the [seven named training videos](person_new.json) and amodal
  JSON files as in the [prior converter](../returning/personpath.py).
  Use `data/person/videos` and `data/person/anno_amodal_2022`. The new wrapper
  verifies the MP4 and annotation bytes before conversion. It keeps the
  earlier keyframe schedule, amodal extent, target filtering and MOT17
  distractor mapping. The results are outside the official protocol.
* [SportsMOT, Cui et al.](https://github.com/MCG-NJU/SportsMOT)
  Use the [pinned publisher archive](https://huggingface.co/datasets/MCG-NJU/SportsMOT/tree/1b0b418ea611a8e934f1e773313e719e4fa1265e/dataset).
  Extract the [three selected sequences](sports.json) of `val.tar` to
  `data/sports/val` including the original `seqinfo.ini` and `gt/gt.txt`.
  The selection uses the publisher's split and sport lists. We used
  [TrackBench archive offsets](https://huggingface.co/datasets/trackbench/sportsmot)
  to retrieve those files without extracting other clips. The replay
  writer preserves the original spatial origin for both trackers.

We screened the new JPEGs for exact content overlap with earlier footage.
The PersonPath22 check sampled the earlier KITTI images.
A hash comparison cannot detect every re-encode or crop. These checks
also cannot establish what was used to pretrain each network.

## Reproduce the held-out comparisons

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
m=benchmarks.mot.visual.adaptive
d=benchmarks/mot/visual/adaptive
o=benchmark-output/adaptive
python -m unittest discover -s benchmarks/mot -t .
python -m "$m.personpath" --videos data/person/videos \
    --annotations data/person/anno_amodal_2022 --out data/person/new
for item in person_new:data/person/new sports:data/sports/val dance_new:data/dance/val
do
    g=${item%:*}
    root=${item#*:}
    python -m benchmarks.mot.visual.returning.extract --spec "$d/$g.json" \
        --root "$root" --out "$o/$g"
    python -m "$m.features" --group "$g" --root "$root"
    python -m "$m.replay" --group "$g" --workers 3
    python -m "$m.prefix" --group "$g" --root "$root" --frames 20 --workers 3
    python -m "$m.score" --group "$g" --root "$root" --workers 3
    python -m "$m.diagnose" --group "$g" --root "$root"
    cmp "$o/$g.json" "$d/results/$g.json"
    cmp "$o/${g}_diagnosis.json" "$d/results/${g}_diagnosis.json"
done
```

The score command checks the hash of each manifest, including its output
hashes, before reading labels. Add `--require-win` to enforce promotion.
It exits nonzero on all three groups. To repeat the second cold-start
check, use the same prefix command with `--name` and the indicated frame
count in place of 20.

| Group | Sequence suffix and prefix length in frames |
| --- | --- |
| PersonPath22 | 00007 (21), 00010 (40), 00012 (34), 00014 (44), 00015 (29), 00016 (21), 00017 (21) |
| SportsMOT | c017 (21), c003 (21), c008 (26) |
| DanceTrack | 0035 (21), 0073 (21), 0025 (40), 0034 (21) |

## Development and optional refit

First reproduce the [prior comparisons](../returning/README.md#checks-and-reproduction)
and retain all original caches. The [regression fit](learned.py) uses
a one-to-one assignment at IoU ≥ 0.30 between the original boxes and the
development annotations. The target is displacement normalized by size
and log changes to width and height. A robust ridge fit caps the influence
of large residuals. Only the learned comparison uses the fitted model.

```sh
python -m "$m.learned" --dev data/2DMOT2015/train --dance data/dance/val \
    --kitti data/kitti/local --person data/person/local/train --out "$o/refit.json"
cmp "$o/refit.json" "$d/weights.json"
for item in dev:data/2DMOT2015/train dance:data/dance/val kitti:data/kitti/local person:data/person/local/train
do
    g=${item%:*}
    root=${item#*:}
    mkdir -p "$o/$g"
    cp benchmark-output/returning/"$g"/*.npz "$o/$g/"
    python -m "$m.features" --group "$g" --root "$root"
    python -m "$m.replay" --group "$g" --workers 3
    python -m "$m.score" --group "$g" --root "$root" --workers 3
    cmp "$o/$g.json" "$d/results/$g.json"
done
```
