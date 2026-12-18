# Can we recover misses and reduce false reports at the same time?

## Decision before scoring

Only `combined` can qualify. The [previous test](../movement/PROTOCOL.md)
still applies. Require at least 67% pooled recall before rounding. On
every video beat both standard OC-SORT and the Covryn source on false
positives, with no loss on matches, switches, breaks, IDF1 or HOTA. Keep
the pooled tests including strictly fewer switches than OC-SORT. Preserve
every existing Covryn match and ID. Reject new isolated holes or more
switches or breaks for any individual. Results for the other methods
will help explain failure modes. They cannot replace the primary result.

We also check two practical outcomes, the number of missed and extra
[line crossings](EVENTS.md) and the ID on return after a missed frame.
These are secondary diagnostics. We time the primary on cached detections
and check its output against the same locked predictions. No result
establishes a control-loop deadline or industrial counting accuracy.

## Data and separation

We used 12 previously scored DanceTrack validation videos from the
[visibility](../visibility/holdout.json), [history](../history/holdout.json)
and [movement](../movement/holdout.json) comparisons to develop all
settings. We tried different histories, score and overlap cutoffs, size
changes and confidence features. These videos also trained the confidence
model and informed the width control. Development results are optimistic.

After excluding all 21 validation videos previously used, the final four
from the [pinned archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
are 0097, 0030, 0058 and 0019 in order of length. We take all 6,469
frames. The JPEG sizes and CRC32 checksums in the archive have no matching
pairs across the new videos or with earlier clips. This cannot exclude
re-encodings or training exposure of the detector. Further independent
testing now needs footage outside this validation split.

All streams share the ordered YOLOX-Nano person detections (threshold
0.10, suppression overlap 0.60). Use the previous [extractor](../history/extract.py)
and pinned OC-SORT with score above 0.50, three successful updates and
BYTE disabled. The Covryn control uses shared motion, emitting only
confirmed observed boxes. Use the same TrackEval configuration, including
0.50 overlap for CLEAR and Identity. Neither the detector nor either tracker
receives the labels. All current decisions use only this and earlier
frames. A withheld or adjusted observation never changes tracker state.
We [record](frozen.json) input and output hashes for all methods and
verify the first 120 frames from each video in independent replays from
images before scoring. The scorer checks every prediction file before
accessing ground truth.

## Which decisions change?

* [Recovery](recovery.py) can add a report on the first missing frame
  after at least three consecutive observations. Compare unreported
  detections to the previous tracked box, a one-step velocity estimate
  and the previous raw detection with weights 40%, 40%, 20%. The best
  match must be mutual and clear of competing boxes, and its size must
  agree. The report uses the average of the previous tracked and current
  measured edges. There is no report without a real current detection.
  Unreported here includes detections on tentative tracks.
* [Shape](shape.py) checks narrow weak observations with little overlap
  against at least five earlier strong heights from the same track.
  A reference height 1.25 to 1.40 times the current height and an even
  shorter raw observation allow 10% growth around the same centre.
  The bolder comparison uses 15% growth with looser conditions.
* [Confidence](confidence.py) uses a fixed [logistic regression](train_confidence.py)
  with 13 features. It scores the risk of a false report from recent
  confidence, motion, shape, detector disagreement and overlap with
  other people. Only tracks with eight consecutive observations, width
  below 34% of height and estimated risk of at least 0.80 can be withheld.
  These settings assume people. No weights change at test time.
* [Combined](policy.py) applies the confidence decision on original reports,
  uses the shape correction for kept reports, then adds the recoveries.
  Each rule also runs alone. Each video starts with empty history.
* `width` tests a simple width adjustment across all reports. Development
  trials of fixed scale changes by aspect ratio favoured width increases
  of 25%, 10%, 5% and 0% in successive bands ending at 0.25, 0.32, 0.50
  and infinity, with an approximate two-to-one penalty for lost overlaps.
  This diagnostic can improve overlap while changing correct assignments.
* `streak` requires three consecutive confirmed observations above 0.50.
  `strict_width` also applies the width adjustment. `carry` uses that same
  adjustment and permits one dip to 0.35 after five strong observations.
  The dip still resets the streak. A frame without a measurement never
  qualifies.
