## What we froze

We took the first 3,000 JPEGs from each of the next three folders in archive
order (153004, 143110, 151341). The [earlier industrial study](https://github.com/Abinavmoto/Covryn/tree/5a4266e666d2ad4fd6e842410064f6ad0a6df8e9/benchmarks/mot/industrial)
used folders 1–3. We checked all 9,000 new JPEGs against those 9,000 earlier
images and found no byte-identical overlap. Two exact repeats within this
test remain in sequence. In 153004, I00003 duplicates I00002. I00000 is
identical in 151341 and 153004. The test covers new clips from one collection.
It does not establish transfer to a new worksite or exclude exposure during
detector pretraining.

Each method received the same ordered YOLOX-Nano truck detections at a 0.10
score floor, including empty updates. Each clip starts with an empty tracker.
We used a 30 fps replay clock because the JPEGs lack capture timestamps.
The [original candidate](https://github.com/Abinavmoto/Covryn/blob/5a4266e666d2ad4fd6e842410064f6ad0a6df8e9/benchmarks/mot/industrial/PROTOCOL.md)
combines a BoostTrack++-inspired score change after a missed frame with a
Frigate-inspired check of detector score history. The other seven original
methods use the same settings as before. Two additional controls apply an
[area check](area_filter.py) to Covryn and the combined candidate. A truck
ID must first cover 7.5–25% of the image. Five missing reports reset admission.
The bounds were selected on the earlier clips. This is a camera-specific
experiment. It cannot identify trucks by itself.

We checked cold starts at 120 and 2,250 frames against each full replay,
then [froze inputs and predictions](frozen.json) before using the labels.
Only current observations and past state are available to the tracker.
Confirmation can delay the first report. Check `prefix_reports` for empty
prefixes, which provide a weaker test than those containing tracks.

We use TrackEval with one truck class. A false positive is one unmatched
report in one frame at 50% overlap. Recall is the percentage of labelled
truck appearances matched. The full [results](results.json) also track
lost matches, split and merged IDs, interruptions and changes per truck.
The scorer inherits the field name `people` from its pedestrian benchmark.
The primary candidate must beat both OC-SORT and unchanged Covryn on pooled
false positives, reach at least 67% recall, and pass all original identity,
per-clip and match-preservation checks. Controls cannot replace the primary
candidate after scoring.
