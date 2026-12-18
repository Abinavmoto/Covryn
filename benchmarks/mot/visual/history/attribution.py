"""Compare reports linked to the same input detections after full-run scoring."""

import numpy as np

from ...trials.streams import frames


def _origin(boxes, det):
    """OC-SORT can round a freshly initialized detector box by a fraction of a pixel."""
    if not len(boxes):
        return []
    hit = np.max(np.abs(boxes[:, None, :] - det[None, :, 1:5]), axis=-1) < 1e-5
    if (hit.sum(axis=1) != 1).any() or (hit.sum(axis=0) > 1).any():
        raise ValueError("Missing or ambiguous detector row")
    return hit.argmax(axis=1)


def _statuses(path, run):
    """CLEAR status follows the saved frame order, including false positives."""
    result = {}
    last = 0
    with path.open(encoding="ascii") as stream:
        for line, status in zip(stream, run.status, strict=True):
            t, identity, _ = line.split(",", 2)
            key = (int(t), int(identity))
            if key[0] < last or key in result or status not in (0, 1):
                raise ValueError("Unordered, duplicate or ignored report")
            result[key] = "TP" if status else "FP"
            last = key[0]
    return result


def compare(data, spec, target, name, runs):
    """Attribute existing matches to shared or exclusive inputs, without rematching.

    The source provides a measured box and ID for each confirmed observation.
    History may change its displayed coordinates or withhold the observation.
    The ID joins these two outputs within a frame. OC-SORT's IDs are unrelated.
    """
    refs = ("merged", "history")
    by_id = {k: _statuses(target / k / "data" / (name + ".txt"), runs[k])
             for k in ("ocsort", *refs)}
    groups = ("shared_candidate", "shared_ocsort", "ocsort_only_ocsort",
              "source_only_high_candidate", "source_only_low_candidate")
    counts = {k: {f"{g}_{s}": 0 for g in groups for s in ("TP", "FP")} for k in refs}
    streams = (frames(data[k], spec["frames"]) for k in ("det", "rows", "ocsort"))
    for t, batch in enumerate(zip(*streams, strict=True), 1):
        det, src, oc = batch
        if any(np.any(rows[:, 0] != t) for rows in batch):
            raise ValueError("Unexpected input frame")
        a = _origin(oc[:, 1:5], det)
        b = _origin(src[:, 8:12], det)
        if np.any(det[a, 5] <= .5) or np.any(det[b, 5] != src[:, 7]):
            raise ValueError("Inconsistent detector score")
        control = {}
        for i, row in zip(a, oc, strict=True):
            key = (t, row[5])
            if key not in by_id["ocsort"]:
                raise ValueError("Missing OC-SORT report")
            control[i] = by_id["ocsort"].pop(key)
        for ref in refs:
            used = {}
            for i, row in zip(b, src, strict=True):
                key = (t, row[1])
                if ref == "merged" and key not in by_id[ref]:
                    raise ValueError("Missing source report")
                if key in by_id[ref]:
                    used[i] = by_id[ref].pop(key)
            for i, status in control.items():
                group = "shared" if i in used else "ocsort_only"
                counts[ref][f"{group}_ocsort_{status}"] += 1
            for i, status in used.items():
                group = "shared" if i in control else (
                    "source_only_high" if det[i, 5] > .5 else "source_only_low")
                counts[ref][f"{group}_candidate_{status}"] += 1

    if any(by_id.values()):
        raise ValueError("Report without a linked detector row")
    for ref, row in counts.items():
        for method, side in (("ocsort", "ocsort"), (ref, "candidate")):
            for status in ("TP", "FP"):
                total = sum(v for k, v in row.items() if k.endswith(f"_{side}_{status}"))
                if total != runs[method].counts[status]:
                    raise ValueError(f"Attribution mismatch on {name} {method} {status}")
    return dict(detections=len(data["det"]), strong=int((data["det"][:, 5] > .5).sum()),
                counts=counts)
