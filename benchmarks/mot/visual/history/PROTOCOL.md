# Can a track's own history prevent false positives?

## What counts as success

Only `history` can qualify. Use the [existing checks](../visibility/PROTOCOL.md)
against the Covryn source tracker with shared motion and the pinned OC-SORT
reference. Require fewer false positives on every video than **both**,
at least as many matches, no more ID switches or breaks, and no decrease
in IDF1 or HOTA. Also require fewer pooled switches than OC-SORT and keep
the [pooled checks](../../evidence.py). Against Covryn, preserve every
previously matched person in every frame, their assigned IDs and each
person's switch and break counts or better. Count new isolated gaps.
Any failure keeps this experiment out of the release.

All decisions use information from the current or earlier frames only.
No waiting for future detections, rewriting a previous frame, or adding
predicted observations. An absent track can still be held internally.
Corrections and reporting decisions never feed back into the tracker.

## Evidence

The [prior four clips](../visibility/holdout.json) are now development
material. We explored size changes, movement of individual edges, peer
overlap, confidence thresholds and duplicate checks on these clips.
We also inspected earlier errors on 0073 and 0034. The choices below are
data dependent. Development scores measure fit to known examples.

For a separate check, sort the pinned DanceTrack validation archive by
JPEG count then name. Exclude all 13 sequences already used. Take the
next four in order, 0079, 0004, 0005 and 0007. Use all 4,811 frames at
20 fps. [Input hashes](holdout.json) identify the files. This is new
footage for these tests within a familiar dataset. Detector training
exposure is unknown. This is a local diagnostic, outside the leaderboard.

At each frame both trackers receive the same ordered person detections
from YOLOX-Nano, confidence threshold 0.10, suppression overlap 0.60.
No extra crops or visual models. Freeze all 13 trajectories per video
and the inputs before scoring. Rerun the first 120 frames of each new
clip from images in isolation and require identical arrays and output
bytes. Verify the [locked manifest](frozen.json) before reading labels
for evaluation. TrackEval uses 0.50 overlap for CLEAR and Identity.

## Reporting rules

All Covryn variants begin from confirmed, observed tracks, with one fresh
instance per video. Use each ID's unedited history. See [policy.py](policy.py).

* **Size.** Require eight preceding consecutive reports, a current score
  below 0.25 and a width below 55% of height. Compare width and height
  with their separate medians over those eight frames. Both must remain
  at least 70% of their typical sizes and at least one must fall below
  85%. Restore half of each shortfall around the current centre.
* **Motion.** Apply the size change only when the centre is within 10%
  of the typical size on both axes of the one-step prediction. Estimate
  velocity from the displacement between five frames ago and one frame
  ago. Require overlap with every other track below 0.20 before and
  after the proposed corrections.
* **Possible duplicate.** Compare height with the last five observed
  heights of this ID, or as many as available, including across gaps.
  Use the median height of reports scoring above 0.50 if available,
  otherwise the median of all those heights. Withhold only when height
  reaches at least 130% of this reference and the original box overlaps
  a stronger original report by at least 0.50. No history means no veto.
* **History** combines the motion check and the possible duplicate veto.

## What explains OC-SORT's results?

The [upstream adapter](../../baselines.py) uses standard `update` with
confidence above 0.50, three consecutive updates and BYTE disabled.
[Control runs](control.py) vary one setting at a time. Lower only the
threshold to 0.30 or 0.20, enable BYTE to associate weaker detections,
or require only one update. Changing the update requirement also changes
the length of OC-SORT's startup exemption.

Keep the same Covryn associations and separately report the measured
boxes, only strong scores above 0.50, or only the third and subsequent
consecutive strong reports per ID. This last rule never backfills the
first two reports. These are diagnostic settings. Compare strong-only
Covryn with one-update OC-SORT and the three-report rule with standard
OC-SORT. Both pairs were chosen on development data. Report actual
recalls on fresh videos, even when they differ.

Trace the standard OC-SORT and Covryn reports to unique input rows in
each frame. Partition the existing full-run matches by shared and
exclusive inputs. Also count false positives by their best overlap
with any label. These are descriptive counts. [An optimistic bound](bounds.py)
uses labels only after scoring to ask how many boxes could match if
each edge could move by 0%, 5% or 10% of its dimension. Keep all source
reports and ignore identity constraints for the bound.
