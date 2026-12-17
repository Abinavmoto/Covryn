# Synthetic ID continuity check

Covryn kept the same ID across both short gaps. When two similar objects
crossed quickly, both methods swapped their IDs despite seeing every box.

| Scene at 10 fps | Matched / reference boxes, both methods | Previous-frame IoU switches | Covryn switches |
| --- | ---: | ---: | ---: |
| One target, 3 then 8 missing frames | 25 / 36 | 2 | 0 |
| One target, 16 missing frames | 20 / 36 | 1 | 1 |
| Two targets crossing between samples | 40 / 40 | 2 | 2 |

- The target moves 5 pixels per frame. After 3 and 8 misses, observations
  resume at frames 11 and 26, respectively, 0.4 and 0.9 seconds after the
  preceding observation. Covryn restored the prior ID on each first return
  (zero additional frames). The baseline never recovered either prior ID.
  After 16 misses the gap between observations reaches 1.7 seconds, beyond
  Covryn's 1.5-second retention window. Both start fresh IDs at frame 24.
- In the crossing, two objects approach at 2 pixels per frame each, then
  accelerate past each other between frames 9 and 10. Both methods assign
  the old left ID to the new left box and vice versa. Each object incurs
  one switch. The boxes alone also fit a scenario where the objects reverse.

## Reproduce

From the repository root with the Covryn wheel installed, run this offline
check against [the recorded results](occlusion.json).

```bash
python -m benchmarks.detection.occlusion | diff -u benchmarks/detection/occlusion.json -
```

Both methods get the same 40 × 80 boxes in left-to-right order, all class 0
and confidence 0.9. The baseline greedily takes one-to-one pairs with the
preceding frame, highest intersection over union first, down to 0.50
inclusive. Unmatched boxes receive fresh IDs. Covryn uses the
[connector settings](../../examples/connectors/replay.py) and exact
detection indices from `tracker.associations()`.

Labels are used only for scoring. Count a switch whenever a target's next
observed ID changes, including across gaps. Match coverage counts assigned
detections, including births, over all target frames. Predictions receive
no credit. Frame numbers start at zero. A null delay means the prior ID
never returned. These hand-built trajectories isolate association with
perfect visible boxes. They cannot establish detector accuracy, typical
field performance or a ranking against other trackers.
