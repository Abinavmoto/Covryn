# Can a fixed camera reject boxes that are too big or too small?

We chose the size limits **after inspecting the labelled truck clips**.
This is a development result. It cannot establish performance on a new camera.

[Frigate's area filters](https://docs.frigate.video/configuration/object_filters/#object-area)
suggested a simple test. A new truck ID becomes visible once a confirmed
observation covers 7.5% to 25% of the image. The [filter](area_filter.py)
then allows changes in size until that ID has been absent for five
consecutive frames. It never edits earlier decisions or fills gaps.
We left the baggage clip unchanged.

| Method on the original four clips | FP | Matches | Recall | ID switches | CLEAR fragments |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard OC-SORT | 126 | 2,195 | 17.11% | 22 | 45 |
| Covryn shared motion | 621 | 6,656 | 51.88% | 10 | 25 |
| Shared motion with area limits | 110 | 6,656 | 51.88% | 10 | 21 |
| Combined experiment | 682 | 7,129 | 55.57% | 9 | 31 |
| Combined with area limits | 169 | 7,129 | 55.57% | 9 | 27 |

The area check removed 511 false boxes from shared motion without losing
an existing match. The improvement came entirely from two truck clips.
On the third truck clip, shared motion still reported 59 false boxes
against OC-SORT's 17. Neither new control reached 67% recall. Changing
the camera angle or zoom could also hide real vehicles.

After [reproducing the original results](https://github.com/Abinavmoto/Covryn/tree/5a4266e666d2ad4fd6e842410064f6ad0a6df8e9/benchmarks/mot/industrial#reproduce), run

```sh
# Start in the release checkout, with the research environment active.
d="$PWD/benchmarks/mot/holdout"
cd ../covryn-research
PYTHONPATH="$PWD" python "$d/area_development.py"
cmp benchmark-output/industrial/area_development.json "$d/area_development.json"
```

The [report](area_development.json) includes per-clip scores, matched identity
checks and fresh replays of the first three quarters of every clip.
