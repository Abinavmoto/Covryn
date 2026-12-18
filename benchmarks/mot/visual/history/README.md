# Why does OC-SORT report fewer false positives?

**The largest difference was which detections the trackers chose to show.**
On four new DanceTrack videos, the current Covryn source reported 1,299
more false positives than standard OC-SORT. Just 17 of that difference
came from detections both trackers showed. The other 1,282 came from
reports unique to one tracker or the other.

**Keep the defaults unchanged.** Using each person's own size and movement
history saved three false positives but lost four correct matches overall.
A separate test beat standard OC-SORT on the combined scores by requiring
three consecutive strong reports. It missed 4,854 matches overall compared
with the current source. That trade-off fails our [requirements](PROTOCOL.md).

[Rules and output hashes saved before scoring](https://github.com/Abinavmoto/Covryn/commit/045e97fc697cabe9bd73ac58f118b22c03fd3b53)
 · [Raw scores](results/holdout.json)
 · [Reproduce the study](REPRODUCE.md)

## What we measured

Every tracker received the same 40,140 YOLOX-Nano detections over 4,811
frames. There were 33,319 labelled appearances of people. One person seen
for ten frames counts ten times. Recall is the share of appearances found.
A false positive is a reported box that the scorer could not match to a
label. A switch means the same person received a different ID. A break
is a gap between matches.

| Setting | False positives ↓ | Matches ↑ | Recall ↑ | ID switches ↓ | Breaks ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard OC-SORT | 846 | 17,349 | 52.07% | 359 | 922 | 27.72 | 23.54 |
| Current Covryn source | 2,145 | 22,322 | 66.99% | 347 | 594 | 32.81 | 28.23 |
| Covryn with size and motion history | 2,142 | 22,318 | 66.98% | 347 | 595 | 32.80 | 28.23 |
| Covryn requiring three strong reports | 804 | 17,468 | 52.43% | 288 | 808 | 29.59 | 24.20 |

IDF1 measures how consistently identities are tracked. HOTA combines
detection and association quality. The source uses the shared motion
setting and is newer than the v0.1.0 release. The history test and
three-report rule are separate experiments. Neither is a new default.

## Where the gap came from

The [pinned OC-SORT code](https://github.com/noahcao/OC_SORT/blob/8462e7e729a93ccd3bd995c0a79a890336cb3a0b/trackers/ocsort_tracker/ocsort.py#L180-L330)
keeps scores above 0.50 with BYTE off. After the first three frames it
requires three consecutive successful updates. A new track starts with
zero updates, so this usually means four sightings. Missing an update
resets the streak. Covryn can report after two sightings and keep an
established ID through weaker detections.

We traced each tracker report back to its input detection, then counted
the original evaluation results. We never compared numeric IDs across
different trackers. The [row checks](attribution.py) reject ambiguous links.

| Input detections shown | Covryn source matches | Covryn source false positives | OC-SORT matches | OC-SORT false positives |
| --- | ---: | ---: | ---: | ---: |
| Both trackers | 17,293 | 858 | 17,310 | 841 |
| Covryn alone, score above 0.50 | 1,948 | 491 | — | — |
| Covryn alone, score at most 0.50 | 3,081 | 796 | — | — |
| OC-SORT alone | — | — | 39 | 5 |

Covryn's 6,316 extra reports included **5,029 valid matches**. Simply
discarding all of them would throw away most of its recall advantage.
This breakdown describes the two full runs. Removing a box can also
change which person another box is assigned to.

## Comparing settings at similar recall

![Recall and false positives at different reporting settings](tradeoffs.svg)

| Setting | Recall | False positives | ID switches | Breaks |
| --- | ---: | ---: | ---: | ---: |
| Standard OC-SORT | 52.07% | 846 | 359 | 922 |
| Covryn, three strong reports | 52.43% | 804 | 288 | 808 |
| OC-SORT, one update | 57.99% | 1,412 | 485 | 1,277 |
| Covryn, strong reports only | 57.90% | 1,298 | 352 | 1,162 |
| OC-SORT, cutoff 0.30 | 61.91% | 2,005 | 665 | 1,143 |
| OC-SORT, cutoff 0.20 | 66.12% | 3,170 | 894 | 1,238 |
| Current Covryn source | 66.99% | 2,145 | 347 | 594 |
| OC-SORT with BYTE | 70.29% | 4,141 | 639 | 1,122 |

Changing the OC-SORT cutoff to 0.20 brought its recall close to Covryn's.
At those settings, Covryn found 291 more appearances with 1,025 fewer
false positives and 547 fewer switches. This comparison concerns one
specific setting. We did not tune OC-SORT for its best possible score.

The three-report rule uses the current and two preceding strong
observations for the same confirmed ID. It leaves earlier frames empty.
No future frame is used, but the first visible report can be delayed.

| Video | Standard OC-SORT false positives | Three-report false positives | Current source false positives | History false positives |
| --- | ---: | ---: | ---: | ---: |
| 0079 | 235 | 215 | 499 | 498 |
| 0004 | 163 | 154 | 304 | 303 |
| 0005 | 174 | 176 | 288 | 288 |
| 0007 | 274 | 259 | 1,054 | 1,053 |

The three-report rule found more people and switched IDs less often
than standard OC-SORT in each video. It passed all six comparisons on
three videos. In 0005 it had two extra false positives and lower IDF1
and HOTA. Against the current source, the rule lost 4,974 individual
matches, gained 120 and changed 45 IDs among retained matches.

## What individual history fixed

The [history rule](policy.py) uses eight consecutive observations to
estimate each person's usual dimensions and predict their next position.
It restores half a moderate size loss on a weak detection if motion
agrees and other tracks stay clear. Separately it withholds a box when
its height jumps and it overlaps a stronger track.

On the [four development clips](results/development.json), the combination
removed 20 false positives, gained nine matches and preserved all 30,903
previous matches and IDs. On the four new clips, correcting size with the
motion check gained two matches and lost two. The duplicate check then
lost four more matches. Overall one retained match changed ID and one
extra break appeared. The primary method failed on all four videos.

## A ninth box for eight dancers

We inspected errors **after scoring**. Video 0007 accounted for 780 of
the 1,299 extra false positives. At frame 1190, the source matched all
eight dancers and added a ninth box between two of them. Track 143 had
only 19.8% overlap with its closest label, already matched to track 126.
OC-SORT reported eight boxes.

In 0007, another track already matched the closest person for 784 of
1,054 false positives. Even perfect placement would leave at least 483
extra boxes, because a frame can contain more reports than people.
OC-SORT had 274 false positives there. Across all four clips, even
letting a corrector see the labels and move every edge by up to 10%
of its dimension would leave [at least 1,264 false positives](bounds.py)
if every source report stayed.

We then [tested a possible duplicate rule](neighbours.py) for a weak
narrow box between two older, stronger tracks. It removed track 143's
extra report at frame 1190. It cut 132 false positives in 0007 with no
lost matches there, but one retained match changed ID. Across the four
[already inspected clips](results/holdout-neighbours.json) it cut 136
false positives and lost one match. On the [earlier clips](results/development-neighbours.json)
it cut 30 and lost 12, including two isolated one-frame gaps.
These are exploratory results. Neither group remains an independent test.

The next question is whether the middle box has motion of its own.
Compare it with both neighbours over time before withholding it. A real
person passing between two others is the most important counterexample.

## Scope

We checked all 13 output streams against cold replays of the first 120
frames of each new video. All matched byte for byte. This checks those
prefixes only. The videos come from one familiar dance dataset and do
not establish performance on conveyors or other cameras. See the
[post-score counts](results/diagnosis.json) and [reproduction steps](REPRODUCE.md).
