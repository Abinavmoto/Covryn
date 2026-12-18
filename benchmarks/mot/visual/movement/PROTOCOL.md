# Can motion and confidence history reduce false positives together?

## Decision fixed before scoring

Only the **combined** method can qualify for promotion. The other eleven
streams explain how the components behave. No setting can replace the
primary method after the test. We keep [the previous rules](../history/PROTOCOL.md)
and add a minimum **67.00% pooled recall**, checked before rounding.

* On every new video the primary method must produce fewer false positives
  than both current Covryn and standard OC-SORT. It must match at least
  as many labelled appearances with no more ID switches or breaks, and
  have no lower IDF1 or HOTA. Keep the previous pooled checks, including
  strictly fewer pooled switches than OC-SORT.
* Each person matched by the current source must still be matched in the
  same frame with the same ID. Check for new isolated gaps and individual
  increases in switches and breaks. An overall gain cannot cancel a loss.
* Report both the absolute target and the comparison with the source on
  the same four clips. The 67% reference came from a different set of
  videos on which the current source measured 66.99%.
* Decisions see the present and past only. No forecasts are emitted and
  no previous output can be changed. The tracker still updates on all its
  original inputs. Nothing withheld or adjusted feeds back into it.

## Selection

We developed on the four [visibility](../visibility/holdout.json) and
four [history](../history/holdout.json) videos. We inspected errors and
varied motion windows, shape, overlap, confidence, flow agreement and
position corrections. The thresholds below reflect that search. The
source and OC-SORT outputs must reproduce the earlier hashes.

We excluded the 17 DanceTrack sequences previously used, sorted the
remaining videos in the [validation archive](https://huggingface.co/datasets/noahcao/dancetrack/tree/a0ba42ac690c41e9850a20e76a0b9450a6fb6a47)
by frame count then name and selected the next four. Use every frame of
0010, 0014, 0047 and 0077 at 20 fps. The [input hashes](holdout.json)
identify those files. No JPEG was byte-identical to any of the other
three clips or to the 10,428 frames from ten earlier clips available
locally. The other seven were excluded by name. This check cannot
detect re-encoding or rule out detector training exposure.

Every method starts with the same ordered YOLOX-Nano person detections
at confidence 0.10 and suppression overlap 0.60. TrackEval uses 0.50
overlap for CLEAR and Identity. The [locked manifest](frozen.json) covers
all 12 output streams, input arrays and clip specifications. For each
new clip replay 120 frames from pixels without the rest of the video.
Require byte-identical detections, observations, flow samples and reports.
The score command checks all output and input hashes before reading
annotations for evaluation. These are local tests on dance footage.

## Which boxes do we show?

The [policy](policy.py) uses the original observed boxes and scores.
The movement and confirmation tests count eight consecutive observations
including the current one. A missing ID resets both histories.

* **Movement.** A thin box can appear between two people. Look for mean
  width divided by height below 0.30, with stronger tracks immediately
  on both sides whose centres are within a quarter of the candidate's
  height vertically. All three need eight observations. The mean free
  horizontal gap between those neighbours must be below 20% of the
  candidate's width. Withhold only if the centre relative to their
  midpoint changes by less than 15% of the current width and 2.5% of
  the current height throughout the window.
* **Confirmation.** Withhold a report only if all eight scores are below
  0.55 and the median width-to-height ratio is below 0.25. The aggressive
  control uses 0.65 and 0.27. This shape test is specific to people.
* **Protection.** After 20 earlier observations with score above 0.50
  and less than 20% of the box covered by any one other track, keep
  reporting this ID through later doubts. Evidence can span gaps. Start
  a new instance per video. This research implementation retains counts
  for the whole video.
* **Correction.** When the filtered centre moves ahead of the detector,
  check that both centres moved forward along the axis of greatest
  relative disagreement since the previous frame. Require a gap above
  10% and at most 20% of that dimension, score above 0.50 and overlap
  below 0.20 with other tracks. Show the smallest rectangle covering
  both the observed and filtered box. This does not change the ID.

The primary method applies both withholding tests, protects established
tracks and corrects the remaining boxes. These combinations separate
the effects.

| Stream | Operation |
| --- | --- |
| `ocsort` | Pinned OC-SORT, score above 0.50, three successful updates, BYTE disabled |
| `merged` | Current Covryn source with shared motion, confirmed and observed |
| `streak` | Only third and later consecutive confirmed reports above 0.50 |
| `movement`, `confirmation`, `aggressive`, `correction` | One rule at a time |
| `unprotected` | Withhold if either movement or confirmation rejects |
| `protected` | As above with protection for established tracks |
| `combined` | Protected decisions plus correction, our primary method |
| `motion_pixels` | The separate image check below |
| `with_pixels` | Also apply the image check to unprotected IDs within the combined method |

## Optional image check

The [flow test](flow.py) samples 30 points per observation and estimates
motion from the preceding image with pyramidal Lucas-Kanade optical flow.
It uses half-resolution greyscale images, checking each point in both
directions between these two frames. A point must return to within one
pixel at this resolution. Require at least five valid points per region.

For a weak narrow box between stronger, older, wider boxes, compare the
motion on each half with the corresponding neighbour's central region.
Withhold only if the sum of the two motion errors is less than 0.3% of
the candidate's height and the neighbours' movements differ by more
than that. Missing evidence keeps the report. The primary method uses
box trajectories only. Computing flow costs additional work.

## How much must withholding alone do?

[Removal limits](limits.py) use the labels after scoring. If positions
and matched IDs stay fixed, every original correct report must stay.
An extra match could only pair an unused report with an unused label.
We count the maximum number of such pairs in each frame before computing
how many reports must go to finish at least one false positive below
OC-SORT. A separate bound permits unrestricted rematching. If OC-SORT
has no false positives, strict improvement is impossible. These limits
do not apply to a method that changes box positions.
