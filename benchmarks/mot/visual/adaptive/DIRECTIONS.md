# Can we move a box more freely when it moves away from its neighbor?

**Keep the original rule.** We tested a single change on two difficult
DanceTrack clips after seeing the original results. The change recovered
six matches overall, but the tracker lost and regained people more often
on both clips. We call each such interruption a fragmentation. It also
left more false positives than OC-SORT on each clip.

The [original policy](policy.py) reduces a box correction when another
box overlaps it. The [follow-up](followup.py) counts a neighbor only if
the proposed correction would increase that overlap. Both rules compare
against unmodified boxes on the current frame. The reported frames and
track IDs stay fixed. Only the box coordinates can change.

| Clip | Rule | False positives | Matches | ID switches | Fragments |
| --- | --- | ---: | ---: | ---: | ---: |
| 0073 | OC-SORT | 217 | 3,200 | 59 | 169 |
| 0073 | Original | 295 | 3,660 | 52 | 109 |
| 0073 | Follow-up | 295 | 3,660 | 52 | 110 |
| 0034 | OC-SORT | 136 | 5,444 | 148 | 353 |
| 0034 | Original | 188 | 6,318 | 133 | 230 |
| 0034 | Follow-up | 182 | 6,324 | 131 | 232 |

Of 10,461 reports, 2,388 boxes changed. TrackEval gained 15 matched
person-frames and lost nine. Two retained matches changed which track ID
was assigned to the person. See the [full results](results/directional.json)
for the OC-SORT comparison, identity metrics and per-clip failures.

## Can better placement alone restore recall?

Each reported box can match at most one person in that frame. On 12 of 14
videos, the original adaptive rule reported fewer boxes than the current
source tracker matched correctly. For each video we subtract the total
number of adaptive reports from current matches, with a minimum of zero.
Even with perfect placement, the shortfall is at least 863 matches for
PersonPath22, 736 for SportsMOT and 1,075 for DanceTrack. We include
ignored reports in this generous upper bound on possible matches.

We also repeated the false-positive comparison after leaving out each
video in turn. The ranges below are adaptive minus OC-SORT. Negative
means fewer false positives. Each group keeps its original direction.
These ranges only describe sensitivity to the choice of clips.

| Sample | All clips | Leave one out | Videos passing all six checks against OC-SORT |
| --- | ---: | ---: | ---: |
| PersonPath22 | −35 | −36 to −13 | 5/7 |
| SportsMOT | −548 | −545 to −134 | 2/3 |
| DanceTrack | +80 | +2 to +131 | 1/4 |

OC-SORT already had zero false positives on two pedestrian clips.
Strict improvement was impossible there. We kept the [original
criteria](PROTOCOL.md) unchanged. For a future study, specify in advance
how to handle a tie at zero.

Check the arithmetic from the published results with Python alone.

```sh
python benchmarks/mot/visual/adaptive/limits.py
```

## Reproduce the two clips

Use the [pinned environment and cache format](REPRODUCE.md). Run from
the repository root. You only need the `.npz` and `.features.npy` files
for `dancetrack0073` and `dancetrack0034` under
`benchmark-output/adaptive/dance_new/`, plus each clip's `seqinfo.ini`
and `gt/gt.txt` under `data/dance/val/<clip>/`.

```sh
python -m benchmarks.mot.visual.adaptive.followup
cmp benchmark-output/adaptive/directional.json benchmarks/mot/visual/adaptive/results/directional.json
```

For a different layout, pass `--cache` with the directory containing the
four cached files and `--root` with the directory containing both clips.
The replay checks the original manifest, models, cached evidence, five
reference trajectories per clip and annotation hashes before scoring.
A successful comparison reproduces this exploratory result. The original
evaluation and tracker defaults are unchanged.
