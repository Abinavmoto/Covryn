# Replay one count on a real apple grader

**Why did the counter go up?** In one second of grading footage, the
detector briefly lost a round object. Covryn kept ID 4, waited for
another observation beyond the line and recorded a right-to-left
crossing. You can inspect both observations and change the timing rule
without running the detector again.

The camera moves. The event describes movement in the image. It cannot
establish fruit throughput. We chose the clip, crop and circle detector
for the demonstration. There are no independent count labels for this clip.

## Replay the saved detections

[Install v0.2.0](../README.md#installation) and run these commands from the
repository root. The [60 detector frames](../examples/connectors/apple.jsonl)
contain boxes and timestamps. You can replay them without a camera, video
decoder, OpenCV or model download.

```sh
covryn-count examples/connectors/apple.jsonl
covryn-count examples/connectors/apple.jsonl --max-event-gap-s 0.1
```

The first command prints one right-to-left event. The second prints only
the zero-count summary on standard error. [Read the evidence](#read-the-evidence)
or regenerate the same inputs below.

## Reproduce the event with v0.2.0

Use this repository's [example script](../examples/connectors/apple_replay.py)
with the [released Python wheel](https://github.com/Abinavmoto/Covryn/releases/tag/v0.2.0).
Start at the repository root in a fresh [Python 3.12 environment](INSTALLATION.md#python-wheels).
The commands below use a POSIX shell. Choose a fresh output folder because
the example replaces its three files on each run.

```sh
set -eu
python -m pip install --only-binary=:all: numpy==2.3.5 opencv-python==4.11.0.86
python -m pip install --no-index --only-binary=:all: --find-links https://github.com/Abinavmoto/Covryn/releases/expanded_assets/v0.2.0 covryn==0.2.0
mkdir -p data
curl -fL https://upload.wikimedia.org/wikipedia/commons/6/6f/Apple_grading_and_packing.webm -o data/Apple_grading_and_packing.webm
run=benchmark-output/apple
python -m examples.connectors.apple_replay data/Apple_grading_and_packing.webm "$run"
python -m json.tool "$run/events.jsonl"
```

The script checks the original WebM's SHA-256 before decoding. It reads
source frames 330–389, numbering the first frame in the file zero.
OpenCV finds circles in a 400 × 200 pixel crop. A filter selects the near
row of the machine. Each circle receives score 1.0, which simply means
that all candidates have equal weight. Covryn associates the boxes.

The reference run used the Linux x86-64 wheel. Other decoders or OpenCV
builds can change the circles. Keep your original `detections.jsonl` for
comparisons.

## Read the evidence

![ID 4 crossed the image line between two readings 117 ms apart](apple-crossing.jpg)

[Footage credit and licence](#footage-credit)

Open `events.jsonl` for the actual event, `detections.jsonl` for the raw
boxes and `tracks.jsonl` for the ID assignments. In this run the event ID
begins with `74c9c3c3e54e`. The line is at x = 200 px. The counter ignores
centres from 196 through 204 px to avoid counting small movements near it.

| Source frame | Replay frame | What happened to ID 4 |
| ---: | ---: | --- |
| 353 | 23 | Detection index 4 was at x = 212 px, to the right. |
| 354–355 | 24–25 | The tracker predicted a position. Neither frame supplied a count. |
| 356–359 | 26–29 | Covryn linked new detections to ID 4 inside the centre band. |
| 360 | 30 | Detection index 4 was at x = 190 px, to the left. The counter recorded one event. |

The source has a nominal rate of 60 frames per second. Adjacent frames
often look nearly identical. In this run, 30 of the 59 adjacent pairs
had identical detection lists. The two missing frames therefore provide
little evidence about performance through a long obstruction.

### Change one rule on the same detections

```sh
covryn-replay "$run/detections.jsonl" > "$run/replayed-tracks.jsonl"
covryn-count "$run/detections.jsonl" > "$run/replayed-events.jsonl"
cmp "$run/tracks.jsonl" "$run/replayed-tracks.jsonl"
cmp "$run/events.jsonl" "$run/replayed-events.jsonl"
covryn-count "$run/detections.jsonl" --max-event-gap-s 0.1 > "$run/strict-events.jsonl"
```

Both `cmp` commands finish silently when the files match byte for byte.
The default window of 0.5 seconds accepts the two observations at
5.883 and 6.000 seconds. A window of 0.1 seconds rejects them. The
stricter event file is empty. About 117 ms separate the observations.
The exact crossing instant and processing latency are unknown.

## Watch two truck tracking decisions

[Watch the 24-second comparison](Covryn-Field-Replay.mp4). We chose these
excerpts after scoring the [first industrial study](https://github.com/Abinavmoto/Covryn/tree/5a4266e666d2ad4fd6e842410064f6ad0a6df8e9/benchmarks/mot/industrial).
They illustrate two specific outcomes. See the [new construction clips](../benchmarks/mot/holdout)
for the separate test.

| Clip and one-based frames | What to watch | OC-SORT | Covryn with shared motion |
| --- | --- | ---: | ---: |
| 134516, 400–639 | The truck on the right keeps ID 2 from frame 577 to frame 596 despite 18 missing reports. | 112 matches | 462 matches |
| 104154, 1390–1569 | The labelled truck is on the right. Repeated boxes over an excavator drive up false reports. | 20 false boxes | 99 false boxes |

Both trackers receive identical YOLOX-Nano truck detections. Colours describe
agreement with the labels at 50% overlap. Only the offline scorer uses the
labels. Totals reset between excerpts. The closing table covers all 10,147
frames from the first study, including its baggage conveyor.

Footage by Dominic Roberts and Mani Golparvar-Fard (2019),
[Mendeley Data v1](https://doi.org/10.17632/fyw6ps2d2j.1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected
and resized frames, played them at an assumed 30 fps and added tracking
overlays and captions. The comparison video is available under CC BY 4.0.

## Film your own fixed-camera test

1. Fix a phone above a table. Mark the image midpoint with tape. Move one
   bottle across the mark and back. Record the expected times and directions
   before viewing tracker results.
2. Start a second take. Place a narrow screen just before the mark and
   repeat. Try a longer pause behind the screen. Keep each take separate.
3. Open the [browser demo](https://abinavmoto.github.io/Covryn/#demo).
   Select **Open file**, check that the detector recognises the bottle
   and select **Export JSONL**. Save the file as `bottle.jsonl`. Exports
   stop at 600 processed frames.
4. Check the two recorded observations for every event. Compare missed,
   extra and late counts to your notes and show any ID change.

```sh
covryn-replay bottle.jsonl > bottle-tracks.jsonl
covryn-count bottle.jsonl --class-id 39 > bottle-events.jsonl
```

The browser detectors use class 39 for bottles and 41 for cups. For a
machined part, [supply boxes from your detector](CONTRIBUTOR_TRACKING_TASKS.md#connector-contract-for-detectionframe-v1)
and use its class ID. The [installed counter](../examples/connectors/COUNTING.md)
counts each ID once in each direction per session. For a continuous
line, verify the logic against an independent count before relying on it.

## Two more tests to record

| Scene | What to record | How to judge the result |
| --- | --- | --- |
| Cartons at a packing station | Mount the camera above the line. Film ten separate cartons, then ten pairs that briefly overlap. Include a stop with a carton on the line. | Have a second person mark each crossing and direction before replay. Compare each event to those marks, count duplicates and misses, and inspect ID changes in the pairs. |
| Trolleys at a dispatch door | From a fixed position, record one full passage, a return, a turn before the line and two trolleys passing close together. | Check that the turn adds no event. For the return, check the direction and ID on both passes. A correct total can hide a duplicate and a miss. |

Use a detector that recognizes your objects, keep people and customer data
out of the shot, and save the original export. Record the processed frame
rate and repeat each run with the same detections. For a 10 Hz export, compare
`covryn-count detections.jsonl` with `covryn-count detections.jsonl --video-fps 10`.
Keep separate events for each run and compare the supporting observations.
Select a line clear of the occlusion when measuring throughput. These are
recording plans. Neither scene has a measured accuracy claim.

## A 30-second recording for X

| Time | Show | Say |
| --- | --- | --- |
| 0–5 s | Original apple grader footage, then the crop | “This counter went up by one. Which two frames explain it?” |
| 5–12 s | Pause on source frame 353, then 354–355 | “Covryn assigned ID 4. Then the detector missed two frames. Predictions alone can’t trigger a count.” |
| 12–19 s | Frame 360 beside the actual event | “The next observation beyond the line came 117 milliseconds later.” |
| 19–26 s | Run both timing rules on the same detection file | “Half a second allows one crossing. A tenth of a second allows none.” |
| 26–30 s | Source credit, licence and repository link | “The camera moves here. Try the same check on your fixed camera.” |

## Footage credit

[Apple grading and packing](https://commons.wikimedia.org/wiki/File:Apple_grading_and_packing.webm)
by Amanpanta1990, via Wikimedia Commons, is licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Covryn cropped the two stills in this guide and added the tracking overlays.
The composite image and the extracted circle detections in
`examples/connectors/apple.jsonl` are available under CC BY-SA 4.0.
The detection file records positions in the foreground crop, with the
timestamps and class labels used in the example.
If you share a modified clip, credit the creator, link to the original
and the licence, describe edits such as cropping, slowing or overlaying
tracks, and publish the adaptation under the same licence. The recording
licence is separate from Covryn's MIT code licence.
