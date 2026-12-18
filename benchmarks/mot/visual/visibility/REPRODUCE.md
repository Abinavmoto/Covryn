# Reproduce the comparison

Run from this branch's repository root. The public release uses an older
tracker. Use the [source build and pinned benchmark environment](../adaptive/REPRODUCE.md#environment)
with the [official baseline adapters](../../setup_baselines.py). Put the
two verified weights in `benchmark-output/visual/models`. These tests ran
on Linux x86-64 with CPython 3.12. Use the pinned dependency versions for
byte comparisons.

Use the publisher's [DanceTrack validation archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
under the applicable dataset terms. The local evaluation uses the same
coordinates and TrackEval conventions as the [earlier study](../adaptive/PROTOCOL.md).
Unpack 0073 and 0034 for development and the [four new clips](holdout.json)
for evaluation. Keep the original eight-digit JPEG names under
`data/dance/val/dancetrackNNNN/img1/` with `gt/gt.txt` and `seqinfo.ini`
in each sequence directory.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
m=benchmarks.mot.visual.visibility
d=benchmarks/mot/visual/visibility
o=benchmark-output/visibility
python -m unittest "$m.test_policy" "$m.test_replay"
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

The extract step runs both trackers on identical rows, then derives the
appearance features from the same images. The freeze step saves the
eight output streams and their hashes. It also extracts the first 120
frames of each held-out video again from a cold start and compares the
evidence and outputs with the full replay. The score step verifies the
manifest, trajectory hashes, labels and metadata before measuring quality.
Pass `--require-win` to the score command to return a nonzero exit status
if the primary method fails any required check. A reproduction can match
the stored scores even if the method fails that test.
