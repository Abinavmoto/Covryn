# What happens when the detector loses confidence?

**Keep this experiment out of the release.** On four new DanceTrack videos,
the proposed tracker found a larger share of people and switched IDs less
often than OC-SORT on every video. It also produced 1,487 more false
positives overall. Only video 0090 passed all six comparisons with OC-SORT.
The proposal missed more people than the current Covryn source on every video.

We tested two changes. First, when confidence drops, keep reporting a person
for up to eight frames while the tracker still links a detection to them
in every frame. Second, try to cover more of the person by widening narrow
boxes and extending some short ones downwards. Both decisions use only
the current and earlier frames. They leave earlier reports untouched.

## Four videos we held back from development

We [saved the rules and output hashes](https://github.com/Abinavmoto/Covryn/commit/d680cf4c40d0c46058a5ccdcdc2f90263324dfdf)
before scoring. We took the next four shortest unused validation videos
in [this archive](holdout.json). Both trackers received the same 71,683
YOLOX-Nano detections across 3,991 frames. The visual experiments also
checked close-ups from the current image. We did not compare speed.
Replaying just the first 120 frames of each video from scratch gave
byte-identical inputs and outputs for those frames.

A match is one correctly located person in one frame. Recall is the share
of the 56,303 labelled person appearances that matched. A false positive
is a reported box without a match. Even a box around a real person can
count as a false positive if its edges are too far off. A switch means
a person was matched to a different ID. A break is a gap between matches.

| Tracker | False positives ↓ | Matches ↑ | Recall ↑ | ID switches ↓ | Breaks ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 1,492 | 20,751 | 36.86% | 776 | 1,902 | 21.96 | 17.01 |
| Covryn source | 3,653 | 30,903 | 54.89% | 799 | 1,462 | 26.98 | 22.11 |
| [Earlier experiment](../adaptive/README.md) | 1,750 | 26,206 | 46.54% | 627 | 1,261 | 26.63 | 20.84 |
| Keep weak detections only | 2,250 | 27,785 | 49.35% | 640 | 1,209 | 27.09 | 21.54 |
| Resize boxes only | 2,463 | 25,493 | 45.28% | 625 | 1,307 | 26.07 | 19.96 |
| Both changes (proposal) | 2,979 | 27,056 | 48.05% | 640 | 1,252 | 26.58 | 20.68 |

IDF1 measures identity consistency. HOTA combines detection and association
quality. The source row uses the shared motion setting in the repository.
The v0.1.0 download predates it. These are local tests on people dancing.
They tell us little about counting parts on a production line.

| Video | False positives, proposal / OC-SORT | Recall, proposal / OC-SORT | ID switches, proposal / OC-SORT |
| --- | ---: | ---: | ---: |
| 0081 | 1,820 / 791 | 45.73% / 40.45% | 234 / 277 |
| 0063 | 633 / 342 | 53.20% / 45.06% | 102 / 154 |
| 0041 | 425 / 247 | 43.71% / 25.55% | 195 / 206 |
| 0090 | 101 / 112 | 53.92% / 41.36% | 109 / 139 |

## Where the proposal failed

1. **Keeping weak detections helped some people and hurt others.** Against
   the earlier experiment, this change added 2,079 boxes. It gained 1,592
   matches and lost 13, for a net gain of 1,579. It added 500 false positives
   and 13 ID switches. Total breaks fell by 52, but 17 people had more breaks.
2. **Resizing the same 30,035 reports cost another 729 matches.** Every
   frame and track ID stayed the same. Video 0081 accounted for 645 of
   the 729 extra false positives. The effect reversed from development,
   where resizing cut false positives from 717 to 295.
3. **Higher totals can hide individual losses.** Against the current source,
   the proposal gained 1,673 matches and lost 5,520. Among people matched
   in the same frame by both, 84 matches changed ID. We also found 95 new
   isolated one-frame gaps.

## What we checked after seeing the scores

We copied only the horizontal edges or only the bottom edge from the
resized boxes into the original reports. This isolates how the saved
coordinates affected scoring. The width calculation itself uses the new
height. These checks are exploratory and use the same videos.

| Box edges changed | False positives on two development videos | False positives on four new videos |
| --- | ---: | ---: |
| None | 717 | 2,250 |
| Left and right | 642 | 2,983 |
| Bottom | 378 | 2,248 |
| All three | 295 | 2,979 |

**Better placement alone cannot recover the missing matches.** A box can
match at most one person in its own frame. Even with perfect edges, the
sum of the smaller of the box count and the labelled person count in
each frame is 29,993. The source tracker already matches 30,903.

We also counted frames with fewer reports than existing source matches.
There were 1,447 such frames. Their shortages add up to at least 2,435
specific source matches we cannot preserve. Gains elsewhere can narrow
the overall shortfall to 910 at best, but cannot restore those exact matches.

The next test should start with all observed source boxes. Use each
track's reliable size history to check a proposed change before widening
a box or dropping a detection. This idea needs fresh videos. The four
used here are now development evidence.

## Check the numbers

Read the [rules](PROTOCOL.md) and [reproduction steps](REPRODUCE.md).
The [development scores](results/development.json) and
[four-video scores](results/holdout.json) include all eight methods.
The diagnostic files for [development](results/development-axes.json)
and [the four new videos](results/holdout-axes.json) record the separate
edge tests and frame limits. Run this from the repository root after
reproducing the original comparison.

```sh
set -eu
m=benchmarks.mot.visual.visibility
d=benchmarks/mot/visual/visibility
python -m unittest "$m.test_diagnose"
for split in development holdout
do
    python -m "$m.diagnose" --split "$split"
    cmp "benchmark-output/visibility/$split-axes.json" "$d/results/$split-axes.json"
done
```
