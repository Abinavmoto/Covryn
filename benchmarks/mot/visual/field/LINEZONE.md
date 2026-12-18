# Would a different counter catch the crossings?

We ran [Supervision 0.34.1](https://pypi.org/project/supervision/0.34.1/)
on the same saved boxes and IDs. This is an exploratory comparison after
scoring. We kept the [120 reference crossings and matching rules](EVENTS.md)
fixed. The reference comes from annotated box centres on four dance videos.
It measures a virtual line, with no independently labelled physical counts.

## When could a machine receive the signal?

We scored each alert at the frame when the counter issued it, using the
vertical position of the current box centre. This includes the wait for
evidence. It excludes computation, camera and network delay. The first
two rows show how changing the timestamp and position alone affects
the same 80 events on the current Covryn source tracks.

| Counter on Covryn tracks | Reported | Matched | Missed | Extra |
| --- | ---: | ---: | ---: | ---: |
| Field estimate between two observations | 80 | 51 | 69 | 29 |
| Field alert at the second observation | 80 | 39 | 81 | 41 |
| Supervision, centre, 1 observation | 238 | 68 | 52 | 170 |
| Supervision, centre, 2 observations | 191 | 59 | 61 | 132 |
| Supervision, centre, 3 observations | 164 | 47 | 73 | 117 |
| Supervision, four corners, 1 observation (default) | 42 | 8 | 112 | 34 |
| Supervision, four corners, 2 observations | 40 | 5 | 115 | 35 |
| Supervision, four corners, 3 observations | 39 | 2 | 118 | 37 |

Using the same field rule at alert time, standard OC-SORT tracks also
matched 39 crossings and produced 24 extras. The two trackers can match
different events. The [raw results](results/linezone.json)
also cover the experimental tracks, direction and each video.

A centre can move across the line many times while a box straddles it.
Requiring all four corners to clear the line changes the event and can
put the alert outside our quarter-second matching window. The reference
uses centres, which favours counters that use a similar definition.
These results cannot rank the counters for a different physical task.

## Reproduce

The [adapter](linezone.py) calls the installed MIT-licensed
[Supervision release](https://github.com/roboflow/supervision/releases/tag/0.34.1)
through `sv.Detections` and `sv.LineZone.trigger`. Each input frame,
including an empty frame, advances the counter. A top-to-bottom line
makes the first returned mask left to right. We varied the anchor and
`minimum_crossing_threshold`. The first qualifying side sets the reference.
Missing or straddling observations do not advance a run. Thirty missing
frames clear the state at the tested settings.

After [reproducing the field outputs](REPRODUCE.md), run these commands
in a separate copy of the benchmark environment from the repository root.
The script checks the installed line counter source, original input labels
and saved report hashes. It never changes a trajectory.

```sh
set -eu
d=benchmarks/mot/visual/field
python -m pip install --only-binary=:all: -r "$d/requirements-linezone.txt"
python -m unittest benchmarks.mot.visual.field.test_linezone
python -m benchmarks.mot.visual.field.linezone > benchmark-output/field/linezone.json
cmp benchmark-output/field/linezone.json "$d/results/linezone.json"
```
