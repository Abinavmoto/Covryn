# Can we verify a returning pedestrian without losing the next observation?

This is a test of an online **reporting policy**. It does not retrain the
detector, change the associations in the Rust tracker, or identify a person
who receives a new tracker ID. We test one main candidate, `combined`.
We fix the policy, fitted parameters, scoring code and hashes of all
trajectories in [lock.json](lock.json) before scoring the three new groups.
All methods run on every selected video. No per-camera threshold selection.

## The split

* **Development** uses all seven previously evaluated [MOT15 sequences](../holdout/mot15.json).
  The second logistic model estimates the probability that a confirmed report
  is a CLEAR false positive. It uses YOLOX confidence, motion, prior risk and
  crop responses. We exclude ignored boxes and fit on six videos to score
  the seventh. Rules and thresholds were explored on these videos, so the
  development totals remain exploratory. The original risk model predates
  this experiment. One final fit on all seven provides weights for every
  new scene.
* **[DanceTrack](dance.json)** includes the five shortest complete validation
  sequences by image count, breaking ties by sequence number. Score all
  2,293 frames at 20 Hz through TrackEval's MOT17 reader.
* **[PersonPath22](person.json)** includes the first seven available training
  videos in filename order. Score all 722 annotated timestamps at a nominal
  5 Hz. Use amodal boxes and the exclusions in [personpath.py](personpath.py).
  Treat excluded boxes as MOT17 distractors. This is a local conversion.
* **[KITTI](kitti.json)** uses 2,250 original PNGs at 10 Hz. Exclude 0013 and
  0017, which appeared in MOT15. Select pedestrian-rich sequences within
  the storage and frame limits in [kitti.py](kitti.py), using label counts
  before inference. Use native KITTI pedestrian preprocessing, including
  occlusion, truncation, small predictions and DontCare.

These are new videos for policy evaluation. Labels were used for preparation,
timestamp alignment, sampling and integrity checks. No holdout performance
was used for fitting or threshold selection. These are public subsets, with
different target definitions and sampling rates. Do not pool them into one
leaderboard score or assume detector pretraining excluded them.

## Decision on frame t

Both trackers receive the same immutable person boxes and scores in the same
order from YOLOX-Nano on each frame (confidence ≥ 0.10, NMS 0.60).
Use the [pinned OC-SORT adapter](../../baselines.py) with its standard 0.50
threshold and BYTE disabled. The Covryn control is the shared-motion video
profile, confirmed observations only. Reproduce both prior YOLOX development
trajectories byte for byte. The experimental path also evaluates **every**
confirmed observation with crop models. This costs extra inference. The
full-frame and crop YOLOX scores are correlated.

1. [Verification](verification.py) requires three consecutive strong hits,
   or two with repeated YOLOX and NanoDet crop support and a high current
   detector score. Older evidence alone cannot approve a report.
2. [Calibration](calibrate.py) estimates false-positive risk on the original
   reports. The [combined rule](policy.py) caps risk at 0.75 for normal
   admission. A corroborated observation below 0.25 risk may continue a
   previously admitted track. After a gap of at least one blank frame, the
   same ID can return immediately with both crop votes, risk below 0.25
   and filtered-to-raw IoU ≥ 0.65. Expire history beyond 2.5 seconds.
3. [Geometry](geometry.py) widens narrow observed boxes by at most 5% of
   width on each side for short boxes and 2.5% otherwise. The center stays
   fixed. A separate [forecast](../repairs/forecast.py) can bridge up to
   0.2 seconds for an absent ID, using past velocity, current common image
   displacement, held size and rejection of overlaps. It cannot replace an
   observation deliberately withheld on this frame.

The single-factor controls are `geometry`, `visual` and `calibrated` (risk
below 0.50). `conservative` uses geometry and a 0.95 risk limit.
`combined_observed` removes forecasts. `without_rescue` removes the
same-frame return exception and maintains its own subsequent history.
None may replace the primary after evaluation.

## Pass criteria

Require fewer false positives than each control on **each video**, no
increase in misses, ID switches or fragmentations and no decrease in IDF1
or HOTA. Apply the existing [pooled checks](../../evidence.py) per dataset,
including strictly fewer switches than OC-SORT. Against merged Covryn,
reject lost matched person-frames, changed IDs on retained matches, new
isolated losses or any person's increase in switches or fragmentation.
A gain elsewhere cannot compensate. Check original and adjusted reports
with fresh CLEAR assignments. Count ignored, matched and false returns
separately. A matched return alone does not prove identity continuity.

Use current and past inputs only. Never revise a past output. Waiting for
more evidence can delay first reporting and counts against recall.
[Prefix replay](prefix.py) independently reruns the first 20 images of
every video without its suffix and verifies detections, evidence, risk
and all serialized trajectories. The evaluator alone may use later frames
to diagnose an isolated loss. A failed gate leaves the tracker unchanged.
