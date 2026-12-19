"""Score MOTChallenge pedestrian tracks with TrackEval, without writing reports."""

from pathlib import Path


def _summary(scores: dict, *, include_tp=False, include_frag=False) -> dict[str, float | int]:
    """Return percentages and integer counts as JSON-native numbers."""
    hota, clear = scores["HOTA"], scores["CLEAR"]
    return {
        # TrackEval reports the mean over 19 IoU thresholds from 0.05 to 0.95.
        "HOTA": 100 * float(hota["HOTA"].mean()),
        "DetA": 100 * float(hota["DetA"].mean()),
        "AssA": 100 * float(hota["AssA"].mean()),
        "MOTA": 100 * float(clear["MOTA"]),
        "IDF1": 100 * float(scores["Identity"]["IDF1"]),
        "IDSW": int(clear["IDSW"]),
        "FP": int(clear["CLR_FP"]),
        "FN": int(clear["CLR_FN"]),
        **({"Frag": int(clear["Frag"])} if include_frag else {}),
        **({"TP": int(clear["CLR_TP"])} if include_tp else {}),
    }


def evaluate(
    gt_root: Path, tracker_root: Path, sequences: list[str], trackers: list[str],
    *, benchmark="MOT17", subsets=None, include_tp=False, include_frag=False,
) -> dict[str, dict[str, dict[str, float | int]]]:
    """Score each tracker with the requested MOTChallenge preprocessing rules."""
    from trackeval.datasets import MotChallenge2DBox
    from trackeval.metrics import CLEAR, HOTA, Identity

    dataset = MotChallenge2DBox({
        "BENCHMARK": benchmark,
        "SPLIT_TO_EVAL": "train",
        "SKIP_SPLIT_FOL": True,
        "GT_FOLDER": str(gt_root),
        "TRACKERS_FOLDER": str(tracker_root),
        "TRACKERS_TO_EVAL": trackers,
        "SEQ_INFO": dict.fromkeys(sequences),  # Read full lengths from seqinfo.ini.
        "DO_PREPROC": True,
        "PRINT_CONFIG": False,
    })
    metrics = (
        HOTA(),
        CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
        Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
    )
    results = {}
    for tracker in trackers:
        scores = {}
        for seq in sorted(sequences):
            raw = dataset.get_raw_seq_data(tracker, seq)
            data = dataset.get_preprocessed_seq_data(raw, "pedestrian")
            scores[seq] = {metric.get_name(): metric.eval_sequence(data) for metric in metrics}
            del raw, data

        # Pool TrackEval's sufficient statistics before computing percentages.
        summaries = {
            seq: _summary(values, include_tp=include_tp, include_frag=include_frag)
            for seq, values in scores.items()
        }
        groups = {"COMBINED_SEQ": sequences, **(subsets or {})}
        for label, names in groups.items():
            summaries[label] = _summary({
                metric.get_name(): metric.combine_sequences({
                    seq: scores[seq][metric.get_name()] for seq in sorted(names)
                })
                for metric in metrics
            }, include_tp=include_tp, include_frag=include_frag)
        results[tracker] = summaries
    return results
