# Testing truck tracking on three new construction clips

**Keep the released settings.** Combining BoostTrack++ and Frigate ideas
added 178 false reports and two ID switches to Covryn for a net gain of
seven matches. The combined method gained 11 matches and lost four.
It missed the 67% recall target and produced more false reports than
OC-SORT on each clip. We tested adaptations within Covryn. We did not
run either the full BoostTrack++ tracker or the Frigate application.

## Results on 9,000 frames

All ten methods saw the same 15,483 detections. There were 8,760 labelled
truck appearances and just one labelled truck ID per clip. This limits what
the test can tell us about maintaining identity when trucks cross.

| Method | False boxes ↓ | Matches ↑ | Recall ↑ | ID switches ↓ | CLEAR fragments ↓ | IDF1 ↑ | HOTA ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OC-SORT | 3,782 | 525 | 5.99% | 19 | 28 | 5.14 | 9.15 |
| ByteTrack | 6,437 | 1,177 | 13.44% | 14 | 39 | 9.09 | 19.52 |
| Covryn shared motion | 7,089 | 1,712 | 19.54% | 23 | 32 | 11.47 | 19.38 |
| Recover weak boxes after a gap | 7,268 | 1,723 | 19.67% | 25 | 32 | 11.42 | 19.81 |
| Check score history | 7,088 | 1,708 | 19.50% | 23 | 32 | 11.47 | 19.39 |
| **Both together** | 7,267 | 1,719 | 19.62% | 25 | 32 | 11.43 | 19.81 |
| Recovery without requiring a gap | 7,269 | 1,724 | 19.68% | 25 | 32 | 11.42 | 19.83 |
| Strict score history | 6,934 | 1,528 | 17.44% | 23 | 28 | 11.36 | 19.27 |
| Shared motion with area check | 5,055 | 1,712 | 19.54% | 23 | 25 | 12.97 | 18.38 |
| Both together with area check | 5,223 | 1,719 | 19.62% | 25 | 27 | 12.92 | 18.56 |

**Which change helped?** A secondary size check removed 2,034 false boxes
from Covryn shared motion and retained every one of its 1,712 matches.
It also cut CLEAR fragments from 32 to 25. Still, it produced 1,273 more
false boxes than OC-SORT and lowered HOTA on every clip. HOTA measures
detection and association across a range of overlap thresholds.

**Why is recall so low?** Even with the correct answers in hand, selecting
the best unmodified detector boxes at 50% intersection over union could
match only 4,726 truck appearances (53.95%). A filter that only removes
boxes cannot bridge that gap. A detector that locates whole trucks more
reliably or a tracker that adjusts box geometry could change this bound.

**What did the false reports overlap?** The [post-test audit](overlap.json)
counted each of the combined method’s 7,267 unmatched reports once. Of those,
26 overlapped a truck by at least 50%, 3,983 overlapped an excavator by at
least 50%, 2,812 overlapped a truck by 30% to under 50% and 446 fell outside
those groups. This priority order avoids double counting. Geometric overlap
alone cannot establish what the detector recognized.

**Zero lookahead.** All 30 replays reproduced the reports through frame
2,250 byte for byte when run without the final quarter of the input.
Every long prefix included reports. The shorter check on clip 151341
produced no reports in the first 120 frames for any method.

The [protocol](protocol.md) describes the sequences, duplicate checks, detector,
reference trackers and pass criteria. The [size limits](AREA.md) were chosen
on the original recordings. [Prediction hashes](frozen.json) and
[per-clip results](results.json) include every method, including failed checks.
CLEAR counts track fragments according to its own matching rules. A fragment
does not capture every stretch of missing reports.

## Reproduce the comparison

Use CPython 3.12 on Linux x86-64 with Rust 1.87+ in a clean virtual environment.
Obtain [Data.zip](https://data.mendeley.com/datasets/fyw6ps2d2j/1) from Dominic
Roberts and Mani Golparvar-Fard (2019), [DOI 10.17632/fyw6ps2d2j.1](https://doi.org/10.17632/fyw6ps2d2j.1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Save it under
`data/` at the repository root. Keep media, annotations and weights local.
The runner uses the earlier research code via a separate checkout.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
echo '0f93379c917b88ce2874a238ce6a8859c5b465b5a9d73e6c8340240c98d3af9f  data/Data.zip' | sha256sum -c -
unzip data/Data.zip 'Data/DetectionTrackingAnnotations.zip' 'Data/video_frames.zip' -d data
for clip in 104154 152129 134516 153004 143110 151341; do
    unzip data/Data/video_frames.zip "frames_ce/$clip/*" -d data/Data
done
git fetch origin refs/pull/29/head
git worktree add --detach ../covryn-research 5a4266e666d2ad4fd6e842410064f6ad0a6df8e9
export PYTHONPATH="$(cd ../covryn-research && pwd)"
python -m pip install . -r "$PYTHONPATH/benchmarks/mot/requirements.txt" opencv-python==4.11.0.86 onnxruntime==1.23.2
(cd "$PYTHONPATH" && python -m benchmarks.mot.setup_baselines)
python - <<'PY'
from pathlib import Path
from examples.connectors.nanodet import download_model
from examples.connectors.yolox import YOLOX_URL, YOLOX_SHA
download_model(Path("benchmark-output/visual/models/yolox_nano.onnx"), YOLOX_URL, YOLOX_SHA)
PY
d=benchmarks/mot/holdout
python "$d/run_holdout.py" extract
python "$d/run_holdout.py" freeze
cmp benchmark-output/holdout/frozen.json "$d/frozen.json"
python "$d/run_holdout.py" score
cmp benchmark-output/holdout/results.json "$d/results.json"
python "$d/overlap_audit.py"
cmp benchmark-output/holdout/overlap.json "$d/overlap.json"
```

The scorer verifies the published prediction hashes and the original
annotation archive before scoring. Different decoders or inference builds
can change the outputs. A failed comparison means the run differs from
the recorded test.
