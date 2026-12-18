# Adaptive localization evaluation

**Primary hypothesis.** On new footage, correcting the centers and sizes
of reported boxes can yield fewer false positives than standard OC-SORT
without reducing recall or identity stability. A matched report is one
person in one frame. A track may account for many reports.

We freeze the method named `adaptive`, the competing variants, scoring code,
pretrained and fitted model references, manifests and trajectory hashes
before scoring any of the new clips. There is one primary method across
all datasets. No camera-specific parameters, retries on different splits
or selection of a substitute winner after scoring.

## Split and controls

The 24 videos from [the prior experiment](../returning/README.md) are
development data. We tried correction strengths, history lengths, admission
and return rules there. The optional regression model uses a fit excluding
the scored dataset on development and one fit from all four groups for new
videos. The main correction uses no regression weights. All experimental
admission policies use the same earlier MOT15 calibration.

| New group | Selection before measuring performance | Frames |
| --- | --- | ---: |
| [PersonPath22](person_new.json) | Next seven available train videos in filename order after the previous seven | 805 |
| [DanceTrack](dance_new.json) | Next four shortest validation clips after the prior five, ties by name | 3,132 |
| [SportsMOT](sports.json) | Shortest validation clip in each of basketball, football and volleyball, ties by name | 1,176 |

PersonPath22 and DanceTrack are tests on new clips from familiar datasets.
SportsMOT is a new domain for our experiments. Use every selected frame
(annotated keyframes only at nominal 5 Hz for PersonPath22). Metadata and
annotation files are used for preparation, integrity and alignment. The
evaluation labels and scores never enter the online policies. Sampling
short clips limits external validity. Source overlap checks cannot rule
out transformed duplicates or detector pretraining exposure.

Use the [same full-frame YOLOX-Nano rows](../returning/extract.py) at
confidence ≥ 0.10 and NMS 0.60 for all methods. The [pinned OC-SORT
adapter](../../baselines.py) uses threshold 0.50 and BYTE off. The original
Covryn control uses observed, confirmed shared-motion tracks. All reported
controls from the prior experiment must reproduce byte for byte on
development. Visual methods additionally inspect the current image,
including a correlated YOLOX crop and NanoDet. This comparison gives
Covryn additional compute.

## Decisions made on the current frame

The [primary](policy.py) uses the prior verification streak and calibrated
continuation rule. It emits no forecasts. An observed ID returning after
a gap must qualify again. A previously admitted ID may continue with two
corroborating crop votes and risk below 0.25. Otherwise require the normal
[visual rule](../returning/verification.py) and risk below 0.75. No past
output is rewritten. An admission delay can still cost recall.

[Geometry](geometry.py) normalizes the raw detection and current crop
center offsets by filtered size. It uses only uninterrupted history, limits
center movement to 25% of width and 10% of height and limits growth to
40% and 20%. For each box compute the maximum IoU with other **unmodified**
observations on this frame. Multiply the entire proposed correction by
`max(0, 1 - 2 × maximum IoU)`. At 0.50 overlap the original box stays
fixed. Corrections never feed back into the tracker.

| Method | What changes |
| --- | --- |
| `merged`, `ocsort`, `combined` | Current Covryn, pinned OC-SORT and the previous candidate |
| `geometry_only` | Guarded correction on every current Covryn observation |
| `competition` | Shift previous candidate boxes only when a crop favors its own track over nearby tracks |
| `appearance` | Veto immediate returns with persistent color and texture disagreement, keeping the previous candidate's later state intact |
| `unchanged_box` | Same emissions as primary, using the original filtered boxes |
| `learned` | Same emissions, bounded correction learned from development annotations |
| `unrestricted` | Same emissions, remove only the competing-box damping |
| `verified_return` | Also allow a prior candidate's immediate return when at least three past crops are available and median band distance is at most 15 |
| `adaptive` | Guarded correction with the primary admission rule |

## Decision rule

Report TrackEval HOTA, IDF1, CLEAR matches, misses, FP, ID switches and
fragmentations separately for each dataset and video. The operating IoU
for CLEAR and Identity is 0.50. Reuse the [previous evaluation
rules](../returning/PROTOCOL.md). SportsMOT uses its supplied pixel xywh
coordinates directly, with one-based time. Score both trackers identically.
PersonPath22 retains the earlier amodal conversion and distractor handling.
The scores are local diagnostics.

* Require strictly fewer FP on every clip than OC-SORT and current Covryn,
  no more misses, switches or fragmentations and no lower IDF1 or HOTA.
  Also require strictly fewer pooled switches than OC-SORT and retain the
  existing pooled checks within each group.
* Against current Covryn, require no lost matched person-frames or changed
  IDs on shared matches, no added isolated interruptions and no individual
  increases in switches or fragmentation.
* Check paired outcomes against the previous candidate and the identical
  mask without a correction. These diagnostics isolate reporting changes
  from box placement. Compare people matched to the same ID immediately
  before and after each gap. Missing evidence stays unknown.
* Independently rerun each new video from cold start without its suffix
  and compare its first 20 frames byte for byte. The evaluator may inspect
  later matches to identify isolated losses. The tracker cannot.

A failed check blocks promotion. No default or production API changes are
part of this research.
