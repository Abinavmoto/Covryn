"""Check how far moving existing boxes could go, using only the archived JSON."""

import json
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
GROUPS = ("person_new", "sports", "dance_new")


def compare(group):
    data = json.loads((RESULTS / f"{group}.json").read_bytes())
    details = json.loads((RESULTS / f"{group}_diagnosis.json").read_bytes())["counts"]
    scores = data["scores"]
    deltas, shortfalls = [], []
    passes = recall_losses = zero_fp = frames = detections = 0
    for name, seq in data["sequences"].items():
        frames += seq["frames"]
        detections += seq["detections"]
        new, oc, current = (scores[k][name] for k in ("adaptive", "ocsort", "merged"))
        # Include boxes ignored at scoring. A bound based on TP + FP could
        # overstate the shortfall if moving a box made it eligible for scoring.
        emitted = details[name]["coordinates"]["reports"]
        if emitted != seq["crops"] - seq["stats"]["adaptive"]["withheld"]:
            raise ValueError(f"Report count mismatch for {name}")
        if new["TP"] + new["FP"] > emitted:
            raise ValueError(f"Too many scored predictions for {name}")
        if len({s["TP"] + s["FN"] for s in (new, oc, current)}) != 1:
            raise ValueError(f"Targets differ for {name}")
        shortfalls.append(max(0, current["TP"] - emitted))
        deltas.append(new["FP"] - oc["FP"])
        zero_fp += oc["FP"] == 0
        recall_losses += new["TP"] < current["TP"]
        passes += (new["FP"] < oc["FP"] and new["FN"] <= oc["FN"]
                   and new["IDSW"] <= oc["IDSW"] and new["Frag"] <= oc["Frag"]
                   and new["IDF1"] >= oc["IDF1"] and new["HOTA"] >= oc["HOTA"])
    total = sum(deltas)
    omitted = [total - d for d in deltas]
    return dict(videos=len(deltas), frames=frames, detections=detections,
                passes=passes, zero_fp=zero_fp, recall_losses=recall_losses,
                fp_difference=total, leave_one_out=[min(omitted), max(omitted)],
                too_few_reports=sum(n > 0 for n in shortfalls),
                minimum_shortfall=sum(shortfalls))


if __name__ == "__main__":
    for dataset in GROUPS:
        print(dataset, json.dumps(compare(dataset)))
