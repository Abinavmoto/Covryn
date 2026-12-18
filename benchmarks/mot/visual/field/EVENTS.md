# Did the tracker count the same crossings?

This benchmark draws a vertical line through the middle of each DanceTrack
video. It applies the same rule to labelled people and tracker reports.
It tests how box movement affects counts in the image. The videos have
no physical counting line or independently labelled crossing events.
People may dance in place, overlap, or cross several times. These results
cannot establish accuracy on a conveyor.

## Repeated crossings

* Convert one-based MOT coordinates back to image coordinates. Use the
  centre of the reported box. Skip zero-marked ground-truth labels.
* Ignore centres within 1% of the image width on either side of the line,
  including the edges. Take the last point outside this band and the next
  point outside it for the same ID. Count a crossing if the sides differ
  and at most 0.5 seconds separate the points.
* Require movement back across the entire band before that ID can count
  again in the original direction. A long pause inside the band can cost
  a crossing. A switch or jump can invent one. The installed counter
  instead uses observed detection boxes and counts each ID at most once
  per direction during a session.

Only after the far endpoint arrives, estimate the time and vertical
position at the line by linear interpolation. This estimates when the
centre passed the line. It does not measure the delay before a live
system could act. No interpolation feeds back into tracking.

Pair events only in the same video, in the same direction, within 0.25
seconds and 5% of image height. Maximize the number of one-to-one pairs,
then minimize the sum of time and height errors divided by their
respective tolerances. Two nearby people can still be confused.
Track numbers from different sources are never compared.

An unpaired reference is a miss. An unpaired report is an extra.
We call an extra near an already matched reference a duplicate candidate.
The remaining extras have no eligible reference. Summing all crossings
alone can hide equal numbers of misses and extras.

## When a person disappears

Use the same per-frame CLEAR assignments as the tracking evaluation.
For each labelled person, look for a matched frame immediately followed
by a miss. Require continuous annotations through 0.5 seconds after the
last match. Exclude incomplete windows and report them as censored,
even when the person returns early. For eligible drops, report whether
the first return by the deadline has the same ID, a changed ID or no
match. Count a one-frame gap when the first match returns two frames
after the last one, regardless of ID.

A tracker that misses someone entirely produces no drops for that
person. Each tracker has its own opportunities for recovery. Compare
these numbers alongside recall, misses and switches. They do not
measure recovery from known physical occlusion.
