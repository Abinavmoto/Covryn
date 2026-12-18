# Can movement and confidence history close the gap to OC-SORT?

**Keep the current tracker unchanged.** On four new videos, combining
the two checks removed nine false positives, lost three correct matches
and gained two. The same number of IDs switched, but two people had an
extra break in tracking. The method failed the predeclared test.

The most useful finding was where the errors came from. On detections
both trackers showed, Covryn had just **seven more false positives**.
The net difference on detections shown by only one tracker was **1,641**.
Covryn also found thousands of people in those extra reports.

[Rules](PROTOCOL.md) · [Commit before scoring](https://github.com/Abinavmoto/Covryn/commit/e8064c0535d2ddd66b905ad736a0363114306ea2)
· [Full scores](results/holdout.json) · [Reproduce](REPRODUCE.md)

## Four new DanceTrack videos

We used 48,136 identical YOLOX-Nano detections over 4,812 frames.
The labels contain 39,921 appearances. A person in ten frames counts
ten times. Recall is the percentage of those appearances found. An ID
switch means a person's assigned ID changed. A break means the tracker
lost a person and later matched them again. TrackEval measures overall
identity consistency with IDF1 and tracking quality with HOTA. Higher
is better for both.

| Method | False positives | Correct matches | Recall | ID switches | Breaks | IDF1 | HOTA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard OC-SORT | 792 | 17,289 | 43.31% | 422 | 1,026 | 23.82 | 21.09 |
| Current Covryn source | 2,440 | 23,967 | 60.04% | 433 | 808 | 26.57 | 24.08 |
| Independent movement check | 2,431 | 23,966 | 60.03% | 433 | 807 | 26.57 | 24.08 |
| Adaptive confirmation | 2,440 | 23,967 | 60.04% | 433 | 808 | 26.57 | 24.08 |
| **Combined, chosen before scoring** | **2,431** | **23,966** | **60.03%** | **433** | **809** | **26.57** | **24.08** |
| Pixel motion check alone | 2,438 | 23,967 | 60.04% | 433 | 808 | 26.57 | 24.08 |
| Require three consecutive strong reports | 741 | 17,449 | 43.71% | 339 | 898 | 25.14 | 21.24 |

The source uses shared motion and reports confirmed observations. It
postdates v0.1.0. The movement check looks for a thin box moving with
the gap between two neighbours. Confirmation checks for eight weak
observations of a narrow shape. The combined method protects established
tracks and adjusts some boxes when the filtered position runs ahead of
the detection. The separate pixel check compares movement in the current
and previous images. It preserved all source matches but saved only two
false positives. None of these methods changes previously reported frames.

The stricter three-report rule beat standard OC-SORT on false positives,
recall, switches and breaks on each video. Its IDF1 and HOTA were lower
on 0010. It gave up **6,518 correct matches overall** against Covryn. This
control helps explain the trade-off. Only the combined method was eligible
for adoption.

| Video | OC-SORT false positives | Covryn false positives | Combined false positives | Covryn recall | Combined recall | Change in breaks vs Covryn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0010 | 43 | 89 | 89 | 89.57% | 89.57% | 0 |
| 0014 | 297 | 1,216 | 1,216 | 51.34% | 51.34% | 0 |
| 0047 | 223 | 650 | 649 | 54.11% | 54.10% | +1 |
| 0077 | 229 | 485 | 477 | 56.17% | 56.17% | 0 |

The combined method kept the same ID on all 23,964 retained matches.
Two people lost matches. There were no new isolated one-frame holes.
Two people had an additional break and one had one fewer. Rounded
aggregate scores hide these differences.

## Why OC-SORT shows fewer false positives

After scoring, we linked each report to its original detector row and
kept its original match outcome. The [OC-SORT version we ran](https://github.com/noahcao/OC_SORT/blob/8462e7e729a93ccd3bd995c0a79a890336cb3a0b/trackers/ocsort_tracker/ocsort.py#L180-L330)
uses scores above 0.50 with BYTE disabled. After startup it requires
three consecutive successful updates. Covryn can keep a confirmed
track visible through weaker detections.

| Who reported this input? | Covryn correct | Covryn false | OC-SORT correct | OC-SORT false |
| --- | ---: | ---: | ---: | ---: |
| Both | 17,241 | 794 | 17,248 | 787 |
| Only Covryn, score above 0.50 | 2,298 | 464 | — | — |
| Only Covryn, score at most 0.50 | 4,428 | 1,182 | — | — |
| Only OC-SORT | — | — | 41 | 5 |

This breakdown describes two complete runs. Withholding a box can change
which person a different box gets matched to. It also matters where a
detector places its box. The evaluation requires intersection over union
of at least 0.50. A real person inside a small box can count as both a
false positive and a miss.

For **1,989 of 2,440** Covryn false positives, the raw detector box
already fell below that overlap with every label. On video 0014 alone
this happened 1,035 times out of 1,216. On that video 835 false reports
had a detector box narrower than 80% of the label that overlapped the
reported box most, with that person still unmatched. These groups can
overlap. The closest label may belong to a different person.
A rule looking for a gap between two tracked people missed this pattern.

## Where could 67% come from?

The [earlier 67% reference](../history/README.md) was 22,322 of 33,319
appearances on different videos. On these new videos we need **26,748**
correct matches, 2,781 more than the source.

* Even if every box could be moved perfectly, the current number of
  reports in each frame caps the total at **26,276 matches (65.82%)**.
  Some frames already have more boxes than people. This leaves a shortfall
  of at least 472 even with perfect placement.
* With the current matches held fixed, 21,729 unreported detector rows
  offer at most **5,228** extra matches at their original positions. That
  would bring recall to 73.13%. Only 240 extra matches are possible above
  0.50 confidence, or 2,634 above 0.25.
* Even allowing arbitrary assignment of all raw detections, video 0077
  tops out at 7,217 of 10,827 appearances (66.66%). A pooled target and
  a target for every video are different requirements.

These [bounds](results/capacity.json) use the labels after the test and
ignore future identity conflicts. They describe what is possible with
perfect choices. They do not measure a deployable tracker. A useful next
test would use current image evidence and earlier track history to recover
unreported detections and check the full extent of partially boxed people.
Test on different clips and count every new false report alongside every
recovered match.

## Why the development result looked better

On [eight development videos](results/development.json), the combined rules
removed 120 false positives and gained seven matches while preserving all
53,225 original matches with the same IDs. Video 0007 alone accounted for
100 of those removals. On the four earlier reference videos within this
set, recall reached 67.00%. We used these clips to choose the rules.

We fixed all 12 output streams for the four new videos before scoring.
Replaying just the first 120 frames of each from images produced exactly
the same outputs for every method. That checks 480 frames for dependence
on later frames, alongside the online implementation. Zero lookahead
means no waiting for future frames. It gives no guarantee about runtime.
These are local tests on dance footage. They establish no performance
claim for a conveyor, robot or official benchmark leaderboard.
