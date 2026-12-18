# Reproduce the comparison

Use the Linux x86-64 source build and [benchmark environment](../history/REPRODUCE.md).
The previous release predates these experiments. Use the pinned OC-SORT
files and the verified YOLOX-Nano weights. Use OpenCV 4.11.0 with one thread
per process. The byte checks include the optical flow samples. Different
hardware or libraries may produce different floating-point results.

Use the original [DanceTrack validation archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
from Sun et al. under the publisher's terms. Extract these directories
to `data/dance/val`, retaining the eight-digit JPEG names, `gt/gt.txt`
and `seqinfo.ini`. This repository contains no dataset images or labels.

| Group | Video IDs |
| --- | --- |
| [Development, first four](../visibility/holdout.json) | 0081, 0063, 0041, 0090 |
| [Development, previous 67% reference](../history/holdout.json) | 0079, 0004, 0005, 0007 |
| [Separate evaluation](holdout.json) | 0010, 0014, 0047, 0077 |

From the repository root, run the following.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.mot.visual.movement
d=benchmarks/mot/visual/movement
o=benchmark-output/movement
python -m unittest discover -s "$d" -t .
for split in development holdout
do
    python -m "$m.replay" extract --split "$split" --workers 2
    python -m "$m.replay" freeze --split "$split" --workers 2
    if [ "$split" = holdout ]; then
        cmp "$o/$split/manifest.json" "$d/frozen.json"
    fi
    python -m "$m.score" --split "$split" --workers 2
    cmp "$o/$split.json" "$d/results/$split.json"
done
```

Each clip has its own tracker state. Extraction runs both trackers on
identical rows and computes the optional flow evidence. Freezing writes
the trajectories for all methods. On the four new videos it independently
runs the first 120 frames again from images. Scoring verifies the manifest
and hashes before opening the labels. Pass `--require-win` to the scoring
command to return exit code 1 when the candidate misses the target. A
successful reproduction does not imply that the candidate qualified.

The stored JSON uses `scores` for TrackEval results, `paired` for exact
changes from the original Covryn source on each person and frame, and
`failures` for the missed requirements. The `removal_limits` section refers
only to deleting source outputs without changing their positions or IDs.
The full policy can change positions. See the [rules](PROTOCOL.md).

## After scoring

The extra diagnostic uses the holdout labels. It cannot choose a tracker
output or change the recorded decision.

```sh
python -m "$m.capacity"
cmp "$o/capacity.json" "$d/results/capacity.json"
```

The [calculation](capacity.py) joins both sets of reports back to input
rows and checks that the original match and false-positive totals agree.
An unused detection means no observed and confirmed Covryn report used
it. A tentative track can already have used that detection internally.
Each extra match needs one such row and one still-unmatched label in
the same frame. The optional 5% and 10% bounds let each edge move by
a fraction of the raw width or height, using the [same maximum matching
calculation](../history/bounds.py) as the previous study. These bounds
use perfect knowledge of the labels and ignore identity conflicts.
