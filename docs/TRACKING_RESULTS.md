# What can Covryn track today?

**Start with the [30-second conveyor demo](https://abinavmoto.github.io/Covryn/).**
A detector draws a box around a carton. Covryn gives that box a number
and tries to keep it as the carton moves. If the count looks wrong,
you can replay the detections and check which two sightings triggered it.

The demo is a simulation. We have yet to measure missed or duplicate
counts on an independently labelled production line.

## Which version should I use?

| If you want to… | Start here |
| --- | --- |
| Try tracking and counting with your own detections | [Download v0.2.0](../README.md#installation). It includes the Rust tracker, Python bindings, replay and counting tools. |
| Try settings for crowded video or a moving image | [Install v0.2.0](INSTALLATION.md#python-wheels). The optional [video settings](MULTI_OBJECT_TRACKING.md#video-profile) can estimate a common shift across the image. They cannot recover a camera’s 3D motion. |
| Reproduce our experiments on people | [Read the frozen study](https://github.com/Abinavmoto/Covryn/tree/215d828952e9c7183ea0c070714c09a84b95c53e/benchmarks/mot/visual/adaptive). The experimental tracker is separate from the download and browser demo. |

**What changed in v0.2.0?** On seven MOT17 training videos,
v0.1.0 changed IDs 925 times. ByteTrack changed them 625 times and
OC-SORT 463 times. The [earlier release](../benchmarks/mot/README.md)
trailed both. A [v0.2.0 shared-motion setting](../benchmarks/mot/IDENTITY.md)
reduced Covryn’s switches to 442 on those videos. We used them for tuning.

## What happened on industrial footage?

The [first construction and baggage comparison](https://github.com/Abinavmoto/Covryn/tree/5a4266e666d2ad4fd6e842410064f6ad0a6df8e9/benchmarks/mot/industrial)
used the same 19,497 detections for every method. The experimental combination
found 473 more labelled boxes than shared motion, with 61 more false boxes.
A [size check](../benchmarks/mot/holdout/AREA.md) reduced errors on the
clips we used to choose the limits. We froze those limits before the
[next 9,000 frames](../benchmarks/mot/holdout). Both changes stay experimental.
The earlier 67% recall came from four DanceTrack development videos.

## What happened on 14 different videos?

We froze the experimental tracker before scoring 5,113 frames. Both trackers
received the same 77,884 person detections, in the same order. Covryn also
looked at close-ups from the current frame. That costs extra work. We did
not compare speed. Neither tracker could use later frames to revise an
earlier answer. Waiting to confirm a track can still delay its first report.

**The experiment produced fewer false positives than OC-SORT on the
pedestrian and sports samples. It produced 80 more on the dance sample.**
The experimental tracker also missed more people than the current source
tracker on every video. That is why we kept the existing defaults.

| Sample | Tracker | False positives ↓ | Recall ↑ | ID switches ↓ |
| --- | --- | ---: | ---: | ---: |
| [Pedestrians, 7 videos](https://github.com/Abinavmoto/Covryn/blob/215d828952e9c7183ea0c070714c09a84b95c53e/benchmarks/mot/visual/adaptive/results/person_new.json) | Experimental Covryn | 50 | 14.43% | 33 |
| PersonPath22 | OC-SORT | 85 | 12.49% | 58 |
| | Covryn source | 398 | 19.47% | 89 |
| [Players, 3 videos](https://github.com/Abinavmoto/Covryn/blob/215d828952e9c7183ea0c070714c09a84b95c53e/benchmarks/mot/visual/adaptive/results/sports.json) | Experimental Covryn | 1,784 | 53.70% | 142 |
| SportsMOT | OC-SORT | 2,332 | 49.53% | 191 |
| | Covryn source | 4,343 | 66.47% | 201 |
| [Dancers, 4 videos](https://github.com/Abinavmoto/Covryn/blob/215d828952e9c7183ea0c070714c09a84b95c53e/benchmarks/mot/visual/adaptive/results/dance_new.json) | Experimental Covryn | 700 | 42.51% | 264 |
| DanceTrack | OC-SORT | 620 | 36.49% | 302 |
| | Covryn source | 2,009 | 48.07% | 339 |

A **false positive** is a reported box that the scorer cannot match to a
labelled target. One bad box over ten frames can count ten times. SportsMOT
labels players, so even a real person on the sidelines can count as a false
positive. **Recall** is the share of labelled appearances that the tracker
matched. At 14.43% recall, it missed roughly 86 out of 100 pedestrian
appearances. An **ID switch** means the scorer linked the same person to a
different tracking number.

The experiment passed all six [comparison checks](https://github.com/Abinavmoto/Covryn/blob/215d828952e9c7183ea0c070714c09a84b95c53e/benchmarks/mot/visual/adaptive/PROTOCOL.md)
against OC-SORT on **8 of 14 videos**. Those checks also cover interruptions
and two measures of tracking quality, IDF1 and HOTA. Two clips already had
zero false positives with OC-SORT, so a strict reduction was impossible.
These are small samples with different labelling rules. The results apply
only to these clips and settings.

## Why we still lose people

A tracker can put a box in the wrong place or decide to show no box at all.
On 12 of the 14 videos, the experiment reported fewer boxes than the
current source tracker had already matched correctly. A single box can
match at most one person in a frame. Even perfect placement would leave
some people missing.

We [retested two difficult dance videos](https://github.com/Abinavmoto/Covryn/blob/301e8c8eb1672737c3aff721fb25299dd2375206/benchmarks/mot/visual/adaptive/DIRECTIONS.md)
after seeing the results. We let a box move more freely when the change
would move it away from a nearby dancer. False positives fell from 483
to 477, compared with 353 for OC-SORT. ID switches fell from 185 to 183,
but interruptions rose from 339 to 342. We rejected that change.

Our [follow-up](../benchmarks/mot/holdout) tested which detections to keep
after an object disappears on new construction footage.

## Help test a real use case

If you can share a failure, [open an issue](https://github.com/Abinavmoto/Covryn/issues/new).
Include the version, frame rate, first wrong frame and what you expected.
A short, anonymized [detection export](../examples/connectors/COUNTING.md)
is often enough. Leave out private video, site names and customer data.
