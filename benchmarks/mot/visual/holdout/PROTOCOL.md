# Locked comparison

**Primary candidate** — `aligned` in [policy.py](policy.py). The SHA-256
values in [lock.json](lock.json) commit to all trajectory hashes, sequence
names and per-method forecast positions on both splits before scoring the
new footage. Scoring refuses a different manifest, changed trajectory or
different detector, metadata or label file. Do not select another method
after inspecting validation. No threshold changes or camera-specific rules.

* **Development** uses all seven MOT17 training scenes with public Faster
  R-CNN detections. Many rules were tried here, including admission,
  crowding, temporal vetoes, centering and motion extrapolation. This is
  exploratory. The original 355 and additional 13 are measured here only.
* **Validation** uses seven previously unused public MOT15 training scenes
  across ETH, KITTI, PETS and TUD. Exclude ADL-Rundle-6 and 8, ETH-Pedcross2
  and Venice-2 due to potential MOT17 overlap. The [input manifest](mot15.json)
  fixes the clips, order, metadata, and hashes. Labels were stored and hashed
  as opaque bytes. The images and public detections were used to generate
  trajectories before scoring. This is a tracker-policy holdout. Pretraining
  exposure cannot be excluded. This is neither a private test nor a leaderboard.
* MOT15 changes the camera **and** the detector. Feed both methods every
  public ACF detection in file order within each frame. Convert one-based
  coordinates to zero-based xyxy. Map signed margins with sigmoid(score / 10)
  to limit saturation at large positive values while preserving the zero
  threshold. This fixed heuristic is uncalibrated. No per-video fitting or
  future normalization. Ignore world coordinates. Use standard OC-SORT
  (0.5, min hits 3, BYTE off), Covryn shared motion, and the existing full
  risk model trained outside MOT15. Only the visual variants use pixels and
  the extra neural models. One crop budget per five observed rows.
* Primary changes only emitted reports. Admit using the disputed decision
  and smoothed evidence or a clipped boundary. Preserve admission while
  observed unless detector confidence and visual support collapse. Two
  consecutive vetoes with high adverse evidence can pause output. A missing
  observation clears admission. Align uncertain established boxes in x
  only when two consecutive crop offsets and the raw measurement agree.
  On missing observations retain PR #18 motion guards and at most 0.2 s of
  forward predictions. Hold the last size before applying the original
  width margin. All variants emit immediately without backfilling.
* Controls include merged Covryn, majority, cautious, disputed and pinned
  OC-SORT. Compare uninterrupted admission, additional support for crowded
  entries, temporal vetoes alone and aligned observations without forecasts.
  Score all complete trajectories using the pinned TrackEval. No dropping
  difficult videos. Report pooled and per-video outcomes separately.

## Criteria

Maintain the prior [pooled and per-video checks](../README.md) and require
strictly fewer false positives on **every** video than OC-SORT and merged
Covryn, with no increase in misses, identity switches or fragmentation,
and no fall in IDF1 or HOTA on any video. Preserve each matched person-frame
and its ID vs merged, with no person having more switches or fragmentations.
Use these checks separately on both sets. No trade between sets or scenes.

The [gap audit](cohorts.py) requires the original ID on the same annotated
person in all three frames. Audit the union of majority and disputed gaps,
count overlaps once and fail on any incomplete triplet or new isolated loss
against merged or disputed. Labels and the following frame are restricted to
evaluation. A higher total match count cannot compensate for a lost match.
