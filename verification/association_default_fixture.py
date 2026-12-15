"""Deterministic default-policy replay, compatible with the preceding release.

Run using each separately installed wheel and compare the complete JSON output.
The two 240-frame streams retain every track field, lost snapshot and diagnostic.
Reference labels are not supplied; this checks behavior compatibility, not MOT
accuracy. The fixed random seed controls empty frames, gaps and confidence dips.
"""

from dataclasses import asdict
import json, math, random
from covryn import MultiObjectTracker, TwoStageConfig
results = []
for stage in (None, TwoStageConfig(max_lost_age_s=1.2)):
    rng = random.Random(20261215)
    tracker = MultiObjectTracker(max_tracks=128, max_detections=64, max_age_s=0.4, two_stage=stage)
    timestamp = 0.0
    history = []
    for frame in range(240):
        timestamp += rng.choice([0.04, 0.07, 0.13, 0.2])
        rows = []
        for target in range(6):
            if rng.random() < .18 or (target == 0 and 40 <= frame < 55):
                continue
            cx = target*45 + (1 if target % 2 == 0 else -1) * 7*timestamp
            cy = (target % 3)*50 + math.sin(timestamp*.2)*3
            width, height = 10+target, 20+target
            rows.append(([cx-width/2,cy-height/2,cx+width/2,cy+height/2],
                         rng.choice([.08,.35,.9,.95]), None if target == 0 else target % 2))
        if frame % 29 == 0:
            rows.append(([1000., 1000., 1010., 1020.], .2, 2))
        if frame % 37 == 0:
            rows = []
        rng.shuffle(rows)
        tracks = tracker.update(timestamp, [r[0] for r in rows], scores=[r[1] for r in rows], class_ids=[r[2] for r in rows])
        history.append(dict(timestamp=timestamp,tracks=[asdict(t) for t in tracks],lost=[asdict(t) for t in tracker.lost_tracks()],diagnostics=asdict(tracker.diagnostics())))
    results.append(history)
print(json.dumps(results, sort_keys=True, separators=(",", ":"), allow_nan=False))
