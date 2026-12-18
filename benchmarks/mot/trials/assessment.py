"""Offline diagnostics. This module does not participate in prediction."""

import numpy as np

from .paired import changes, trace
from .streams import archive, source


def review(risk, status):
    """Charge ignored rows against a per-stream 5% manual review budget."""
    if risk.shape != status.shape or not np.isfinite(risk).all():
        raise ValueError("Risk and original assignment rows must align")
    high = np.argsort(-risk, kind="stable")[:(len(risk) + 19) // 20]
    return dict(n_rows=len(risk), reviewed=len(high), review_fp=int((status[high] == 0).sum()),
                original_fp=int((status == 0).sum()))


def audit(group, data, cache):
    root = source(data, group)
    result = {}
    for name, metrics in archive(group)["scores"]["original"].items():
        if name == "COMBINED_SEQ":
            continue
        print("Auditing", name, flush=True)
        old = trace(root, cache, name, "original", name[:5])
        new = trace(root, cache, name, "joint", name[:5])
        if any(metrics[k] != v for k, v in old.counts.items()):
            raise ValueError(f"Original assignment mismatch for {name}")
        paired = changes(old, new, same_tracker=True)
        risk = np.load(cache / (name + ".risk.npy"))
        result[name] = dict(paired=paired, review=review(risk, old.status), joint_counts=new.counts)
    first = next(iter(result.values()))
    result["COMBINED_SEQ"] = {
        section: {field: sum(row[section][field] for row in result.values()) for field in fields}
        for section, fields in first.items()
    }
    return result
