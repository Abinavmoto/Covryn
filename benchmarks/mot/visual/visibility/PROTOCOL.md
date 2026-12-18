# Can we recover missing reports without introducing new mistakes?

## Decision before scoring

The primary method is `continuity`. It changes the boxes we show and which
observations we report. It leaves the tracker's internal state, detector
inputs and assigned IDs alone. It sees the current frame and earlier ones.
No output can be filled in or revised afterwards.

We use the [previous decision rule](../adaptive/PROTOCOL.md#decision-rule).
For **each** new video require strictly fewer false positives than both
OC-SORT and the current source tracker. Require at least as many matches,
no more ID switches or interruptions, and no lower IDF1 or HOTA. Also
require fewer pooled ID switches than OC-SORT and the earlier pooled checks.
Against the source tracker, check the same individuals frame by frame for
lost matches, changed IDs, isolated gaps and increases in switches or
interruptions. Any failure blocks promotion. All other variants are diagnostics.

## Two changes

* **Keep a visible person through a confidence dip.** A report accepted
  by the [earlier method](../adaptive/policy.py) starts or renews an
  allowance of 0.4 seconds, rounded to frames. During that time, keep
  reporting that ID while the tracker still links it to a detection on
  every frame. A missing detection cancels the allowance. Reports kept
  this way cannot renew it. At 20 frames per second this is eight frames.
* **Estimate how much of the person is hidden.** With at least four
  confirmed observations, use the upper quartile of their heights for
  scale and the median bottom edge as an estimate of foot position.
  If the box ends more than a quarter of that scale above this line,
  extend it down towards 80% of the scale, stopping at the line or a
  75% increase in height. Never shorten it. For narrow boxes add up to
  15% width symmetrically, tapering the increase to zero as the width to
  height ratio goes from 0.50 to 0.75. A distant or crouching person
  can look like a partially hidden person. This is the main risk.

| Output | Boxes | Which detections are reported |
| --- | --- | --- |
| `ocsort` | Pinned OC-SORT | Standard OC-SORT at 0.50 with BYTE off |
| `merged` | Current Covryn source | Confirmed and observed, shared motion enabled |
| `geometry_only` | Earlier correction | Every source observation |
| `adaptive` | Earlier correction | Earlier confirmation rule |
| `retention` | Earlier correction | Earlier rule plus the allowance |
| `extent` | New correction | Earlier confirmation rule |
| `all_observed` | New correction | Every source observation |
| `continuity` | New correction | Earlier rule plus the allowance |

## Selection and controls

We used DanceTrack 0073 and 0034 for development after examining
[the previous errors](../adaptive/DIRECTIONS.md). We tried different
width and height adjustments, confirmation streaks, evidence thresholds
and retention lengths. The two development clips are excluded from
validation. Development controls must reproduce the earlier trajectory
hashes for the source tracker, OC-SORT, adaptive and geometry alone.

We sorted the pinned DanceTrack validation archive by frame count and
then by name. The nine shortest sequences already appeared in prior work.
We initially selected the next two, then expanded to four before scoring
to match the previous study size. The [four clips](holdout.json) are 0081,
0063, 0041 and 0090, in that order. Use every frame of each. This tests
new clips within one familiar dataset. Short videos may not represent
other scenes. We cannot rule out prior detector training exposure.

Apply the [same evaluation conventions](../adaptive/PROTOCOL.md). Both
trackers receive the same ordered full-image YOLOX-Nano detections at
confidence 0.10 and suppression overlap 0.60. Visual methods also see
current-frame crops, at extra cost. No speed comparison is intended.
TrackEval scores people with a 0.50 overlap threshold for CLEAR and
Identity. Compare each output with the source tracker and the original
adaptive variant. Report gains and losses separately.

An initial check found that the first 20 frames of 0063 contained no
confirmed observations. Before scoring, we increased the cold-start
replay to the first 120 frames from pixels on every new clip.
Compare all input arrays and output streams byte for byte. This
checks those prefixes only. Freeze all trajectory hashes before opening
the annotations for scoring. Images and annotations stay out of Git.
