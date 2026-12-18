# Which tracking errors change a count?

**Keep the tracker unchanged.** On four new DanceTrack videos, the
three changes together kept every previously matched person under the
same ID and recovered three more appearances. They prevented two breaks.
False positives stayed at 2,460, against 929 for standard OC-SORT.

One practical finding emerged in a [separate comparison](REFERENCES.md)
after the test. Using ByteTrack to check the evidence behind a crossing
reduced extra alerts from 41 to 28. Correct alerts stayed at 39 of 120.
This leaves 81 missed crossings. A real counting system needs a much
stronger result on footage from the intended camera.

[Rules](PROTOCOL.md) · [Commit before scoring](https://github.com/Abinavmoto/Covryn/commit/5e611fd31b7108bf12c6a101109459324d178ba4)
· [Full metrics](results/holdout.json) · [Reproduction steps](REPRODUCE.md)

## Four unseen videos

We tested all 6,469 frames of the four remaining unused videos in the
DanceTrack validation split. Every tracker received the same 45,397
YOLOX-Nano detections. The labels contain 39,794 appearances. A person
seen in ten frames counts ten times. Recall is the share found. A
false positive here means a box without a matching label in that frame.
A break occurs when tracking is lost and later resumes. IDF1 measures
identity consistency and HOTA combines detection and association quality.
Higher is better for those two scores.

| Method | False positives | Correct | Recall | ID switches | Breaks | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 929 | 23,353 | 58.685% | 545 | 1,186 | 21.68 | 24.47 |
| Current Covryn source | 2,460 | 28,376 | 71.307% | 516 | 896 | 21.89 | 25.35 |
| Recover missed detections | 2,462 | 28,378 | 71.312% | 516 | 895 | 21.88 | 25.35 |
| Reconstruct partial boxes | 2,459 | 28,377 | 71.310% | 516 | 895 | 21.89 | 25.35 |
| Adaptive confidence | 2,459 | 28,376 | 71.307% | 516 | 896 | 21.89 | 25.35 |
| **All three, chosen before scoring** | **2,460** | **28,379** | **71.315%** | **516** | **894** | **21.89** | **25.35** |
| Adjust width by shape alone | 2,354 | 28,482 | 71.574% | 512 | 879 | 21.96 | 25.27 |
| Require three strong reports and adjust width | 807 | 23,694 | 59.542% | 416 | 1,002 | 21.20 | 23.84 |

All variants use the present and past only. We independently replayed
the first 120 frames of every video from images and checked all 11 output
streams byte for byte. No correction changes the underlying tracker
state. The Covryn source uses shared motion and reports confirmed,
observed tracks. It is newer than the v0.1.0 release.

The earlier 67% reference came from different footage. The source
already exceeded 67% here. The comparison below shows why both a
pooled target and a check against the source on each video matter.

| Video | OC-SORT false positives | Source false positives | All three false positives | Source recall | All three recall | All three change in breaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0097 | 46 | 95 | 95 | 91.80% | 91.80% | 0 |
| 0030 | 371 | 1,125 | 1,125 | 43.23% | 43.25% | −2 |
| 0058 | 127 | 358 | 357 | 90.30% | 90.30% | 0 |
| 0019 | 385 | 882 | 883 | 65.68% | 65.69% | 0 |

The combined method preserved all 28,376 original matches and IDs,
with no individual increase in breaks or switches. IDF1 declined slightly
on 0019. It failed the false-positive test on every video. The strict
width control beat standard OC-SORT on false positives, recall, switches
and breaks on every clip. It gave up 4,682 matches overall against
Covryn and scored lower than OC-SORT on pooled IDF1 and HOTA.

Width adjustment alone looked useful in aggregate. It gained 168 matches
and lost 62. Ten retained matches changed ID and four new isolated
holes appeared. That fails the identity and retention requirements.

## Where the gap comes from

We traced each original report back to its detector input [after scoring](results/diagnosis.json).
On detections both trackers used, Covryn had 921 false positives and
OC-SORT had 919. The 6,615 detections only Covryn showed included
5,076 correct matches and 1,539 false positives. The 61 only OC-SORT
showed included 51 matches and ten false positives. Filtering everything
unique to Covryn would discard a large part of its coverage advantage.

On the [12 development videos](results/development.json) the combined
method had reduced false positives from 8,238 to 8,124 and gained 26
matches with no losses. The confidence rule alone saved 102 false
positives there and only one on the four new clips. The settings were
chosen on those 12 development videos. The gains did not carry over.

## What happened at the counting line?

The [virtual line](EVENTS.md) uses the centre of the image and a narrow
band to reduce repeated triggers. Matching checks direction, time and
vertical position. The label events are derived from annotated boxes.
The subjects are dancers. A conveyor or a robot requires its own footage
and independent labels.

| Tracking method | Correct crossings | Missed | Extra |
| --- | ---: | ---: | ---: |
| OC-SORT | 45 | 75 | 18 |
| Covryn source | 51 | 69 | 29 |
| All three changes | 51 | 69 | 29 |
| Strict width control | 44 | 76 | 15 |

These scores estimate crossing time between two observations. Among
the 29 extra source events, 14 had the same labelled person at both
ends, four had different people and 11 lacked a match at one or both
ends. These observations can flag a possible cause. They cannot establish
why a particular crossing was missed. A live system must also wait until
it observes the far side. See [alert-time results](LINEZONE.md) and
[tests using existing projects](REFERENCES.md).

In the [half-second return check](EVENTS.md) the source had 875 eligible
drops. The combined method had 873. Among those 873, 402 came back with
the same ID, 210 with another ID and 261 remained missing. Single-frame
gaps declined from 167 to 165. A person missed throughout has no drop.

## Cost on one CPU

[Three replays](results/timing.json) covered 19,407 frame updates on a
shared AMD EPYC 7763 server, CPython 3.12.16. Times are milliseconds
per frame with cached detections. The source time includes evidence
collection. The Python checks add work after the Rust tracker. Sampling
order is fixed. Percentiles of separate stages need not add up.

| Stage | Median | p95 | p99 |
| --- | ---: | ---: | ---: |
| Source with evidence | 0.115 | 0.287 | 0.591 |
| Three checks alone | 0.400 | 0.822 | 1.848 |
| Source and checks together | 0.536 | 1.046 | 2.371 |
| OC-SORT adapter | 1.187 | 2.503 | 4.183 |

The measurements exclude image decoding, detection and event processing.
They do not establish camera-to-controller latency, hard deadlines,
edge-board performance or a universal speed advantage.
