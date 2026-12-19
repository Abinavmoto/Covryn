"""Post-hoc camera calibration on previously scored footage. Run after score.py."""

from collections import Counter
from io import StringIO
import json

import numpy as np

from benchmarks.mot.run import file_hash, write_frame
from benchmarks.mot.trials.streams import frames
from benchmarks.mot.visual.returning.score import measure
from area_filter import AreaAdmission
from benchmarks.mot.industrial.replay import HERE, OUT, PRIMARY, SOURCES, TRUCKS, stream
from benchmarks.mot.industrial.score import BELT, compare, verify


def replay_area(method, name, data, length):
    _, _, width, height, fps, _ = SOURCES[name]
    update = stream(method, width, height, fps, Counter())
    gate = AreaAdmission(width, height) if name in TRUCKS else None
    output = StringIO()
    for t, batch in enumerate(frames(data, length), 1):
        rows = update(batch[:, 1:])
        write_frame(output, t, rows if gate is None else gate.update(rows))
    return output.getvalue().encode("ascii")


def main(out=OUT):
    verify(out)
    methods = ("covryn", "combined")
    checks = {}
    for name in PRIMARY:
        source, category, _, _, _, length = SOURCES[name]
        raw = np.load(out / (source + ".npy"), allow_pickle=False)
        rows = raw[(raw[:, 1] == category) & (raw[:, 0] <= length)][:, [0, 2, 3, 4, 5, 6]]
        stop = 3 * length // 4
        checks[name] = {}
        for method in methods:
            full = replay_area(method, name, rows, length)
            prefix = replay_area(method, name, rows[rows[:, 0] <= stop], stop)
            expected = b"".join(r for r in full.splitlines(True) if int(r.split(b",")[0]) <= stop)
            if not prefix or prefix != expected:
                raise ValueError(f"Empty or changed {method} prefix for {name}")
            original = (out / method / "data" / (name + ".txt")).read_bytes()
            if name not in TRUCKS and full != original:
                raise ValueError("Area admission must leave non-truck clips unchanged")
            target = out / (method + "_area") / "data" / (name + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(full)
            checks[name][method] = dict(sha256=file_hash(target), prefix_frames=stop,
                                        prefix_reports=len(prefix.splitlines()))

    root = out / "labels"
    specs = json.loads((HERE / "earth.json").read_bytes())["sequences"]
    for name in PRIMARY:
        expected = specs[name]["labels_sha256"] if name in TRUCKS else BELT[name]
        if file_hash(root / name / "gt/gt.txt") != expected:
            raise ValueError("Changed source labels")
    args = dict(root=root, target=out, group="industrial", names=PRIMARY)
    _, baseline = measure("covryn", **args)
    results = {}
    for method in methods:
        key = method + "_area"
        scores, traces = measure(key, **args)
        for v in scores.values():
            v["recall"] = 100 * v["TP"] / (v["TP"] + v["FN"])
        audit = {n: compare(baseline[n], traces[n]) for n in PRIMARY}
        results[key] = dict(metrics=scores, versus_unfiltered_covryn=audit)
    report = dict(post_hoc=True, calibrated_on=list(TRUCKS), checks=checks, results=results)
    (out / "area_development.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
