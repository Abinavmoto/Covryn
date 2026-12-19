"""Post-hoc controls only. Test OC-SORT's low-score pass and longer replay prefixes."""

from io import StringIO
import json
import numpy as np

from ..baselines import build_tracker
from ..run import file_hash, write_frame
from ..trials.streams import frames
from ..visual.returning.score import measure
from .replay import HERE, OUT, PRIMARY, METHODS, SOURCES, TRUCKS, run
from .score import BELT, verify


def main():
    verify(OUT)
    root = OUT / "labels"
    checks = {}
    controls = OUT / "controls"
    specs = json.loads((HERE / "earth.json").read_bytes())["sequences"]
    for name in PRIMARY:
        source, category, width, height, fps, length = SOURCES[name]
        raw = np.load(OUT / (source + ".npy"), allow_pickle=False)
        rows = raw[(raw[:, 1] == category) & (raw[:, 0] <= length)][:, [0, 2, 3, 4, 5, 6]]
        update = build_tracker("ocsort_byte", fps, width, height)
        buf = StringIO()
        for t, frame in enumerate(frames(rows, length), 1):
            write_frame(buf, t, update(frame[:, 1:]))
        target = controls / "ocsort_byte" / "data" / (name + ".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(buf.getvalue().encode("ascii"))
        # Force fresh tracker states without the last quarter of each input.
        stop = 3 * length // 4
        active = {}
        for method in METHODS:
            prefix, _ = run(method, rows[rows[:, 0] <= stop], width, height, fps, stop)
            lines = (OUT / method / "data" / (name + ".txt")).read_bytes().splitlines(True)
            expected = b"".join(r for r in lines if int(r.split(b",")[0]) <= stop)
            if prefix != expected:
                raise ValueError(f"Changed {method} prefix for {name}")
            active[method] = len(prefix.splitlines())
        checks[name] = dict(sha256=file_hash(target), score_above_half=int((rows[:, 5] > .5).sum()),
                            prefix_frames=stop, prefix_reports=active)
    for name in PRIMARY:
        expected = specs[name]["labels_sha256"] if name in TRUCKS else BELT[name]
        if file_hash(root / name / "gt/gt.txt") != expected:
            raise ValueError("Changed source labels")
    scores, _ = measure("ocsort_byte", root=root, target=controls, group="industrial", names=PRIMARY)
    for data in scores.values():
        data["recall"] = 100 * data["TP"] / (data["TP"] + data["FN"])
    report = dict(post_hoc=True, checks=checks, ocsort_byte=scores)
    (OUT / "controls.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
