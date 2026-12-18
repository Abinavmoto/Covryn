# Reproduce recovery, box reconstruction and confidence checks

Use a Linux x86-64 source build with the [pinned Python environment](../adaptive/REPRODUCE.md#environment).
Install the [verified OC-SORT adapter](../../setup_baselines.py) and place
the checked YOLOX-Nano weight in `benchmark-output/visual/models/yolox_nano.onnx`.
No other detector is used. All development and test runs require the
same source tracker. The published v0.1.0 predates these changes.

Download the [original DanceTrack validation archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
from Sun et al. under the publisher's terms. Keep each directory under
`data/dance/val` with its original `img1/*.jpg`, `gt/gt.txt` and
`seqinfo.ini`. Images, labels, tracker trajectories and detector weights
are excluded from this repository.

| Group | Video IDs |
| --- | --- |
| [Development A](../visibility/holdout.json) | 0081, 0063, 0041, 0090 |
| [Development B](../history/holdout.json) | 0079, 0004, 0005, 0007 |
| [Development C](../movement/holdout.json) | 0010, 0014, 0047, 0077 |
| [Evaluation](holdout.json) | 0097, 0030, 0058, 0019 |

From the repository root, use the following commands.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.mot.visual.field
d=benchmarks/mot/visual/field
o=benchmark-output/field
python -m unittest discover -s "$d" -t .
for split in development holdout
do
    python -m "$m.replay" extract --split "$split" --workers 2
    python -m "$m.replay" freeze --split "$split" --workers 2
    if [ "$split" = development ]; then
        python -m "$m.train_confidence" --root data/dance/val \
            --cache "$o/development" --target "$o/development"
    else
        cmp "$o/holdout/manifest.json" "$d/frozen.json"
    fi
    python -m "$m.score" --split "$split" --workers 2
    cmp "$o/$split.json" "$d/results/$split.json"
done
python -m "$m.timing" --repeats 3
```

The training command checks the fixed confidence coefficients against
a fresh fit on the development set. It never overwrites them. Each
stream has its own source clip and the same ordered detector boxes as
the other methods on that clip. During freezing the evaluation clips
also run from scratch for 120 frames from images. Different decoders,
floating-point libraries or platforms may change output hashes. Stop
if any verification fails. Optional `--require-win` on the scoring command
returns exit status 1 if the chosen method misses the target.

The results contain full TrackEval scores, gains and losses relative to
the source, exact pass criteria, estimated line crossings and short gaps.
See [event definitions](EVENTS.md) and [protocol](PROTOCOL.md). Timing
uses a fresh tracker per clip on each pass. It checks all three timed
report streams against their stored hashes, including IDs and positions.
It includes array preparation, the source evidence needed for these
checks and Python adapter overhead. It excludes image decoding, detector
inference, serialization and evaluation. The loops always run in the
same order. Timing varies with the machine and load.

## Follow-up after seeing the scores

```sh
python -m "$m.diagnose" > "$o/diagnosis.json"
cmp "$o/diagnosis.json" "$d/results/diagnosis.json"
```

This command rechecks the locked predictions, reconstructs the CLEAR
matches at each end of missed and extra crossings, and checks which
detections the two source trackers shared. It has no effect on tracking,
the event matching criteria or the decision to adopt the candidate.

## Compare existing open source projects

The [follow-ups](REFERENCES.md) use previously scored videos. Install
the original verified ByteTrack files as well as OC-SORT, using the
[benchmark dependencies](../../requirements.txt). From the same shell
used above, run these commands in a copy of the benchmark environment.
The optional Supervision install does not change Covryn's dependencies.

```sh
python -m "$m.controls" --workers 2
cmp "$o/controls/results.json" "$d/results/controls.json"
python -m "$m.confirm_events" > "$o/confirm_events.json"
cmp "$o/confirm_events.json" "$d/results/confirm_events.json"
python -m "$m.time_support"
python -m pip install --only-binary=:all: -r "$d/requirements-linezone.txt"
python -m "$m.reuse" --workers 2
cmp "$o/reuse/results.json" "$d/results/reuse.json"
python -m "$m.linezone" > "$o/linezone.json"
cmp "$o/linezone.json" "$d/results/linezone.json"
python -m unittest discover -s "$d" -t .
```
