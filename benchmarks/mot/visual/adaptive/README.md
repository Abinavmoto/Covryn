# Can adaptive boxes beat OC-SORT on new footage?

**Two pooled wins, one loss, no change to defaults.** The adaptive policy
had fewer false positives (FP), higher recall and fewer ID switches than
OC-SORT on new PersonPath22 and SportsMOT clips. On DanceTrack it had
80 more FP. The full per-video comparison passed on 8 of 14 clips.
The candidate lost recall against current Covryn on every clip.

[We froze the candidate and all trajectory hashes](https://github.com/Abinavmoto/Covryn/commit/17b3bfae7b61a0019e1b35d8f8c8d95911b4aad7)
before scoring. See the [protocol](PROTOCOL.md), [policy](policy.py) and
[lock](lock.json). The preceding [24-video study](../returning/README.md)
provided development data. This evaluation used 5,113 additional frames,
including a new sports domain. Each tracker received the same 77,884
YOLOX-Nano person detections in the same order. Visual methods also inspected
34,726 confirmed observations using extra current-frame crops. Compute costs
differ. We made no latency or real-time claim.

## Results

FP counts boxes. Recall is matches divided by annotated person-frames.
Frag counts CLEAR fragmentations. Each link contains full per-video and
pooled TrackEval results for 11 methods. The three datasets have different
targets, so we report them separately.

| New videos | Tracker | FP ↓ | Matches ↑ | Recall % ↑ | ID switches ↓ | Frag ↓ | IDF1 ↑ | HOTA ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [PersonPath22, 7](results/person_new.json) | OC-SORT | 85 | 2,306 | 12.49 | 58 | 128 | 19.02 | 20.82 |
| | Current Covryn | 398 | 3,595 | 19.47 | 89 | 177 | 27.05 | 24.77 |
| | Previous candidate | 108 | 2,801 | 15.17 | 38 | 104 | 23.63 | 22.81 |
| | Adaptive | **50** | 2,664 | 14.43 | **33** | **76** | 22.74 | 23.11 |
| [SportsMOT, 3](results/sports.json) | OC-SORT | 2,332 | 6,706 | 49.53 | 191 | 455 | 34.47 | 29.90 |
| | Current Covryn | 4,343 | 8,999 | 66.47 | 201 | 319 | 37.55 | 33.14 |
| | Previous candidate | 1,943 | 7,250 | 53.55 | 154 | 349 | 38.57 | 31.63 |
| | Adaptive | **1,784** | 7,270 | 53.70 | **142** | **317** | 38.93 | 32.47 |
| [DanceTrack, 4](results/dance_new.json) | OC-SORT | **620** | 11,661 | 36.49 | 302 | 753 | 21.67 | 19.66 |
| | Current Covryn | 2,009 | 15,360 | 48.07 | 339 | 563 | 23.74 | 23.07 |
| | Previous candidate | 1,073 | 13,995 | 43.80 | 283 | 523 | 23.61 | 22.17 |
| | Adaptive | 700 | 13,585 | 42.51 | **264** | **487** | 23.51 | 22.12 |

On both the PersonPath22 and DanceTrack samples, the previous candidate
kept more matches than adaptive. Merely moving the boxes did not cause
that decline. Adaptive requalifies a track after a gap, drops forecasts
and requires continuing evidence. We separate these effects below.

### Why the result fails the promotion check

Adaptive had fewer FP than OC-SORT on nine clips, tied on one and lost on
four. It had higher recall on 12 clips and no more switches on 12. These
are the six exceptions to the full comparison. Differences are adaptive
minus OC-SORT. For matches, positive means higher recall.

| Clip | Δ FP | Δ matches | Δ switches | Regressions or ties that fail |
| --- | ---: | ---: | ---: | --- |
| PP22-00010 | +1 | −3 | 0 | FP, recall, Frag, IDF1, HOTA |
| PP22-00015 | 0 | +13 | +3 | FP tie, switches, HOTA |
| Football c017 | −3 | −65 | −32 | Recall |
| DanceTrack 0025 | +1 | +89 | +2 | FP, switches, Frag |
| DanceTrack 0034 | +52 | +874 | −15 | FP |
| DanceTrack 0073 | +78 | +460 | −7 | FP, IDF1, HOTA |

The [paired audit](score.py) also checks the same person at the same instant
against current Covryn. It found 980 lost and 49 gained matches on PersonPath22,
1,962 lost and 233 gained on SportsMOT, and 2,213 lost and 438 gained on
DanceTrack. Even a positive net change cannot satisfy a requirement to
preserve every existing match.

## How much came from geometry?

[Geometry](geometry.py) combines the filtered box, raw measurement, a
current crop proposal and short uninterrupted history. A competing box
reduces the correction linearly, reaching zero at 0.50 overlap.
We compared the exact same reports before and after this correction.
[Post-hoc checks](diagnose.py) verified all 26,071 frame and tracker-ID keys
and found changed coordinates on 25,573. The table includes individual
gains and losses after rerunning CLEAR assignment.

| Dataset | FP before → after | Gained matches | Lost matches | Δ switches | Δ Frag |
| --- | ---: | ---: | ---: | ---: | ---: |
| [PersonPath22](results/person_new_diagnosis.json) | 82 → 50 | 48 | 16 | −2 | −10 |
| [SportsMOT](results/sports_diagnosis.json) | 1,861 → 1,784 | 182 | 105 | −3 | −20 |
| [DanceTrack](results/dance_new_diagnosis.json) | 880 → 700 | 348 | 168 | +1 | −20 |

**Moving boxes alone improved FP and matches on 11 clips, tied on one
and hurt two.** It caused 16 isolated losses. Nine retained person-frames
on DanceTrack were matched to different IDs by CLEAR even though no tracker
ID was rewritten. Football lost 13 matches from correction while basketball
gained 90. The net effect conceals which people were affected.

Applying the guarded correction directly to every current Covryn observation
(`geometry_only`) increased matches by 71, 188 and 246 across these three
groups and removed 73, 188 and 246 FP respectively. Switches changed by
+1, −1 and +1. This is the most promising path for retaining current recall.

### What the other branches tell us

* **Competing tracks.** Compared with undamped corrections on the same
  observations, damping avoided six switches on SportsMOT at unchanged FP.
  On DanceTrack it avoided five switches while adding 31 FP. The separate
  [exclusive crop test](competition.py) on the previous candidate removed
  seven DanceTrack FP but added 11 switches.
* **Identity after a gap.** The primary method waits for a fresh streak.
  Its zero immediate returns are a consequence of that rule. Allowing
  immediate returns with a positive [appearance vote](identity.py) recovered
  14, 5 and 94 matches, while adding 2, 1 and 14 switches respectively.
  Of the 94 matched DanceTrack returns, 39 matched the same person across
  the gap, 12 a different person and 43 had unknown prior identity.
  Color agreement alone cannot establish continuity.
* **Learned correction.** With the same emitted IDs, the
  [regression model](learned.py) produced 52, 1,758 and 672 FP respectively.
  It reduced DanceTrack FP by 28 relative to adaptive but added 13 switches.

### What remains unexplained

[SportsMOT](https://github.com/MCG-NJU/SportsMOT) scores active players.
A generic person detector can correctly locate a spectator or official and
still receive an FP. The difference in FP with **zero** player overlap
was 909 vs 1,469. With any player overlap it was 875 vs 863. Volleyball
accounts for 414 of the 548 fewer FP overall. These counts cannot identify
the role of each person.

On DanceTrack, the FP gap is 80. Of the 700 adaptive FP, 577 overlapped
an unmatched annotation by at least 0.30 IoU with no overlap reaching
0.50. Another 57 reached 0.50 against at least one person but remained
unmatched, compared with eight for OC-SORT. In clip 0073 the near misses
against unmatched people were 256 vs 186. In clip 0034 the FP reaching
0.50 were 35 vs four. The next test should distinguish a badly placed box
from two boxes competing for one person. These observations were made
after scoring. Future confirmation requires fresh footage.

## Development and validation

The development comparisons were used for method selection and cannot
substitute for validation. The adaptive policy beat OC-SORT on all four
pooled development comparisons. It failed individual clips.

| Development set | FP adaptive / OC-SORT | Matches | Switches |
| --- | ---: | ---: | ---: |
| [MOT15](results/dev.json) | 1,632 / 2,364 | 11,036 / 10,935 | 121 / 127 |
| [KITTI](results/kitti.json) | 331 / 398 | 2,756 / 2,333 | 65 / 68 |
| [PersonPath22](results/person.json) | 149 / 155 | 3,252 / 2,858 | 109 / 111 |
| [DanceTrack](results/dance.json) | 343 / 396 | 8,215 / 6,161 | 130 / 174 |

Every new clip was run from a cold start with just the first 20 frames.
[Prefix replay](prefix.py) reproduced all seven evidence arrays and all
11 output streams byte for byte. An additional check stopped at the first
changed emitted box overlapping a competing observation after frame 20
through frame 140, using frame 40 when absent. All 14 prefixes matched
(381 frames, overlapping the first check). Neither check proves causality
for every possible input. All decisions are computed one frame at a time,
with no backfill. Waiting for confirmation can still delay a report.

See [reproduction instructions](REPRODUCE.md) for input sources, hashes,
commands and checks. The scores use public subsets and local evaluation
rules. No official leaderboard, industrial-camera or robot performance
claim follows from these videos.
