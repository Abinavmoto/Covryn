# Reproduce the history comparison

Use a Linux x86-64 source build and the [pinned environment](../adaptive/REPRODUCE.md#environment).
Install the [official OC-SORT adapter files](../../setup_baselines.py)
and place the checked `yolox_nano.onnx` weight in
`benchmark-output/visual/models`. This study has no crop verification
or NanoDet inference. The published alpha predates the source tracker.

Use the [DanceTrack validation archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
from Sun et al. under the publisher's terms. Extract the four
[development](../visibility/holdout.json) and four [evaluation](holdout.json)
directories under `data/dance/val`. Preserve the eight-digit JPEG names
in each `img1`, the original `gt/gt.txt` and `seqinfo.ini`. No images,
labels or model weights are included in this study.

From the repository root, run the following with the same package versions.
Differences in the decoder or numerical libraries can change output bytes.

```sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.mot.visual.history
d=benchmarks/mot/visual/history
o=benchmark-output/history
python -m unittest discover -s "$d" -t .
for split in development holdout
do
    python -m "$m.replay" extract --split "$split" --workers 2
    python -m "$m.replay" freeze --split "$split" --workers 2
    if [ "$split" = holdout ]; then
        cmp "$o/holdout/manifest.json" "$d/frozen.json"
    fi
    python -m "$m.score" --split "$split" --workers 2
    cmp "$o/$split.json" "$d/results/$split.json"
done
```

The development run must also reproduce both source and OC-SORT
trajectory hashes from the previous experiment. The new run checks
all output hashes and the image-based cold starts. A separate
`--require-win` flag on the score command returns exit code 1 if
the primary method misses the target. Reproducing a failed experiment
is a successful reproduction.

## Additional analysis after opening the scores

The following commands use the same caches and never replace the locked
outputs. The neighbour check is exploratory on both groups. Use different
footage for a future independent test.

```sh
python -m "$m.diagnose"
cmp "$o/diagnosis.json" "$d/results/diagnosis.json"
for split in development holdout
do
    python -m "$m.neighbours" --split "$split"
    cmp "$o/$split-neighbours.json" "$d/results/$split-neighbours.json"
done
python -m "$m.plot"
```

The score files include the individual videos and combined TrackEval
scores. `paired` tracks which specific people gained or lost matches.
`attribution` splits matches by the detector rows each method reported.
`best_overlap` uses the highest overlap with any label for each false
positive. `fp_floor` is an optimistic lower bound if we must keep every
source report and can move its four edges independently. A box can be
used at most once and each person matched at most once in each frame.
Dropping the identity constraint can improve on the scorer's result
even when no edge moves.

The diagnosis groups a false positive with the person having the highest
overlap. A person being matched elsewhere suggests competition for the
same label. It does not prove that a particular box can be dropped safely.
The width diagnostic counts boxes under 80% of that person's labelled
width and between 80% and 120% of their height. This uses labels after
scoring. The experimental neighbour check itself uses only observed
track boxes, ages and confidence scores.

The scripts are for offline evaluation. The history prototype stores up
to five heights for each ID seen in a video, including inactive IDs.
Test memory use and add expiry before considering a continuous stream.
