# What can we reuse from other projects?

**A second tracker can check a count without deleting the original
track.** On four DanceTrack clips, requiring ByteTrack to support the
two observations behind each Covryn alert reduced extra alerts from
41 to 28. Both versions matched 39 of 120 crossings at alert time.
Standard OC-SORT matched 39 with 24 extras. The remaining misses are
too frequent for an unattended counter.

We ran these comparisons after seeing the [locked test](README.md).
They use the same four videos and are exploratory. We did not promote
a control to replace the original candidate. This folder contains
benchmark adapters only. No external tracker code, binaries, recordings
or weights are redistributed.

## 1. Use an existing tracker to double-check a disputed count

[ByteTrack](https://github.com/FoundationVision/ByteTrack/tree/d1bf0191adff59bc8fcfeaa0b33d3d1642552a99)
uses a second association pass for weaker detections. We ran its original
tracker through the repository's [existing adapter](../../baselines.py).
For each frame we paired its boxes one to one with the current Covryn
source using at least 0.50 overlap. A count passes if the observations on
both sides of the line match the same ByteTrack ID. IDs from different
trackers are never assumed equal. Both trackers see the same detections,
so they can make the same mistake.

No track is deleted. Unsupported alerts are flagged for review. We score
the automatically accepted alerts only. No human correction is assumed.
This is a replay of a possible machine-vision workflow. Nothing is
connected to a PLC. The second tracker needs the earlier frames for its
own history even if only a few events are checked.

| Clip | Source correct / extra | With ByteTrack correct / extra | Flagged | OC-SORT correct / extra |
| --- | ---: | ---: | ---: | ---: |
| 0097 | 8 / 10 | 8 / 8 | 2 | 8 / 5 |
| 0030 | 1 / 11 | 1 / 5 | 6 | 2 / 4 |
| 0058 | 7 / 9 | 7 / 8 | 1 | 6 / 11 |
| 0019 | 23 / 11 | 23 / 7 | 4 | 23 / 4 |
| Total | 39 / 41 | 39 / 28 | 13 | 39 / 24 |

These are [alert-time scores](results/confirm_events.json). They use the
frame when the crossing can first be reported. If we instead estimate
the earlier crossing time and height between observations, the source
matches 51 events with 29 extras and the supported subset matches 49
with 18 extras. Equal totals alone do not prove identical event matches.
The [comparison with Supervision LineZone](LINEZONE.md) explains how
timestamp and anchor choices affect the result.

On the same AMD EPYC server, [a separate pass](results/time_support.json)
over 6,469 frames added a median 0.827 ms and p99 of 3.839 ms per frame
for ByteTrack and spatial pairing. This measured pairing in memory
at full precision. The saved event replay paired the six-decimal MOT
exports. Timing excludes the detector, the source tracker and alert I/O.
It cannot predict performance on an edge device.

## 2. Test weak-detection recovery with the original implementations

We ran [OC-SORT](https://github.com/noahcao/OC_SORT/tree/8462e7e729a93ccd3bd995c0a79a890336cb3a0b)
with and without its existing BYTE option and verified that the original
OC-SORT output was identical to the frozen run. ByteTrack used a tracking
threshold of 0.50, a buffer of 30 and match threshold 0.80. Each run used
the same 45,397 ordered inputs. [Raw scores](results/controls.json) include
the source revisions and output hashes.

| Method | False positives | Recall | ID switches | Breaks | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 929 | 58.68% | 545 | 1,186 | 21.68 | 24.47 |
| OC-SORT with BYTE | 3,835 | 72.19% | 818 | 1,423 | 23.38 | 26.59 |
| ByteTrack | 2,413 | 68.62% | 495 | 983 | 22.07 | 24.61 |
| Covryn source | 2,460 | 71.31% | 516 | 896 | 21.89 | 25.35 |
| All three Covryn checks | 2,460 | 71.31% | 516 | 894 | 21.89 | 25.35 |

The change in OC-SORT alone is instructive. Allowing the second pass
found 5,374 more correct appearances but added 2,906 false positives
and 273 switches. The reporting policy changes the trade-off substantially.

## 3. Test filters before adding another dependency

We compared [Supervision's five-frame smoother](https://supervision.roboflow.com/latest/detection/tools/smoother/)
and two rules inspired by [Frigate's score history](https://docs.frigate.video/configuration/object_filters/).
The latter are our own small adaptations. We did not run the Frigate
application. We also tried the same ByteTrack pairing on individual
boxes. These experiments change reports and are distinct from the
event-only check above.

| Change to Covryn source | False positives | Recall | ID switches | Breaks |
| --- | ---: | ---: | ---: | ---: |
| Supervision smoothing | 3,212 | 69.42% | 513 | 997 |
| Median above 0.50 on each update | 1,351 | 64.45% | 469 | 1,025 |
| Keep reporting after median first passes | 2,048 | 69.38% | 475 | 864 |
| Require ByteTrack agreement on every box | 1,900 | 68.89% | 503 | 925 |
| Require agreement only for weaker boxes | 2,132 | 70.01% | 529 | 998 |
| Average paired boxes, keep others | 2,440 | 71.36% | 521 | 906 |

The median uses three consecutive observations, padded with zeros at
first. A missing observation resets it. Keeping an admitted track visible
until its first missing observation saved 412 false reports and 41
switches but cost 768 correct appearances. [All results](results/reuse.json)
include per-video scores. None beats the standard OC-SORT false-positive
count while preserving source recall and identity.

## 4. What to test on an actual line

For a fixed belt, start with an independent reference such as a photoeye
or an encoder-linked part log where available. Record the pulse time,
direction, both bounding boxes, the track ID and the time the software
could first issue the alert. Include a stopped belt, reverse motion, two
parts touching and a part behind a guard. Compare missed, extra and late
events separately. A sensor can also miss touching parts, so inspect
disagreements against the video.

For tracking research, [BoostTrack++](https://arxiv.org/abs/2408.13003)
is a useful untested reference. It uses shape, position uncertainty and
overlap to reassess confidence before assignment. The current experiment
adds a detection only after association. A new comparison could test
pre-assignment evidence on established tracks while keeping the original
birth rule. Consult the [authors' shape calculation notice](https://github.com/vukasin-stanojevic/BoostTrack/blob/fb5bfc3a8f067476565e753b3a73df4d757c9d03/README.md#L144-L161)
and exclude offline interpolation. We did not benchmark BoostTrack++.
