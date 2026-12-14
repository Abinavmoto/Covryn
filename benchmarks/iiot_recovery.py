"""Replay the known SKAB temperature-gating failure with explicit reacquisition.

This is a development regression on inspected data, not an independent holdout.
The frozen protocol and original normal-data model are recorded in the result.
No dataset labels enter an estimator; no timing or fault-detection claim is made.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess

from filterpy_rust import ScalarSensorFilter, ReacquisitionPolicy, __version__, _core
from iiot_skab_data import DATASET_SHA256, download_dataset, load_recordings

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(archive, output_dir, *, with_plot=False, export_replay=False):
    protocol_path = HERE / "iiot_recovery_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    if protocol["archive_sha256"] != DATASET_SHA256:
        raise ValueError("The recovery protocol requires the pinned SKAB archive")
    recording = next(r for r in load_recordings(archive)
                     if r.name == protocol["recording"])
    source_path = HERE / protocol["calibration_source"]
    source = json.loads(source_path.read_text())
    model = source["calibration"][protocol["channel"]]["settings"]
    limits = protocol["recovery"]
    policy = ReacquisitionPolicy(
        min_rejections=limits["min_rejections"],
        min_duration_s=limits["min_duration_s"],
        max_gap_s=limits["max_gap_s"],
        max_measurement_span=limits["max_measurement_span_r_std_multiple"]
        * math.sqrt(model["measurement_variance"]),
    )
    common = dict(process_variance_rate=model["process_variance_per_s"],
                  measurement_variance=model["measurement_variance"],
                  stale_after_s=protocol["stale_after_s"])
    estimators = {
        "ordinary": ScalarSensorFilter(**common),
        "gated": ScalarSensorFilter(**common,
            max_mahalanobis_squared=model["gate_nis_threshold"]),
        "reacquisition": ScalarSensorFilter(**common,
            max_mahalanobis_squared=model["gate_nis_threshold"], recovery=policy),
    }
    histories = {name: [] for name in estimators}
    errors = {name: [] for name in estimators}
    previous = {name: None for name in estimators}
    values = recording.values[protocol["channel"]]
    for timestamp, measurement in zip(recording.timestamps, values):
        timestamp, measurement = float(timestamp), float(measurement)
        for name, estimator in estimators.items():
            if previous[name] is not None and timestamp >= protocol["warmup_seconds"]:
                # F=1: the previous posterior is this pre-update forecast.
                errors[name].append((previous[name] - measurement) ** 2)
            row = estimator.observe(timestamp, measurement)
            histories[name].append(row)
            previous[name] = row.estimate

    methods = {}
    for name, rows in histories.items():
        recoveries = [row for row in rows if row.recovery_action != "none"]
        methods[name] = {
            "sample_count": len(rows),
            "update_counts": {status: sum(row.update_status == status for row in rows)
                              for status in ("initialized", "accepted", "rejected", "missing")},
            "maximum_estimate_age_before_update_s": max(row.estimate_age_before_update_s or 0.0 for row in rows),
            "maximum_estimate_age_after_update_s": max(row.health.estimate_age_s or 0.0 for row in rows),
            "maximum_accepted_update_age_s": max(row.health.accepted_update_age_s or 0.0 for row in rows),
            "stale_post_update_count": sum(row.health.freshness == "stale" for row in rows),
            "reinitializations": len(recoveries),
            "forecast_count": len(errors[name]),
            "forecast_rmse_against_recorded_observation": math.sqrt(sum(errors[name]) / len(errors[name])),
            "recovery_events": [{
                "timestamp_s": row.timestamp_s,
                "update_status": row.update_status,
                "candidate_nis": row.mahalanobis_squared,
                "recovery_reason": row.recovery_reason,
                "confirming_rejections": row.recovery_rejections,
                "estimate_age_before_update_s": row.estimate_age_before_update_s,
                "accepted_update_age_after_s": row.health.accepted_update_age_s,
            } for row in recoveries],
        }
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    result = {
        "protocol": protocol,
        "archive_sha256": digest(archive),
        "calibration_results_sha256": digest(source_path),
        "evaluated_settings": {**common, "gate_nis_threshold": model["gate_nis_threshold"],
                               "recovery": asdict(policy)},
        "unit": source["calibration"][protocol["channel"]]["unit"],
        "methods": methods,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "package_version": __version__, "base_commit": commit,
                        "installed_extension_sha256": digest(_core.__file__)},
        "source_sha256": {str(path.relative_to(HERE.parent)): digest(path) for path in (
            Path(__file__), protocol_path, HERE.parent / "src/sensor.rs",
            HERE.parent / "src/python_sensor.rs", HERE.parent / "python/filterpy_rust/sensor.py")},
        "limitations": [
            "Previously inspected recording: development regression, not independent generalization evidence.",
            "Recorded sensor values are not clean physical-state truth.",
            "Supplied labels never enter the estimator; no fault classification is scored.",
            "A sustained biased sensor can satisfy the same reacquisition policy as a process change.",
            "Model variance is a normal-data proxy, not calibrated instrument uncertainty.",
            "No processing-time, memory or end-to-end latency benchmark is performed here.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if export_replay:
        with (output_dir / "replay.jsonl").open("w") as stream:
            for index in range(len(values)):
                row = {name: asdict(rows[index]) for name, rows in histories.items()}
                stream.write(json.dumps(row, allow_nan=False) + "\n")
    if with_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axis = plt.subplots(figsize=(11, 4.8), layout="constrained")
        minutes = recording.timestamps / 60.0
        axis.plot(minutes, values, color="#a7b1bf", linewidth=0.9, label="Recorded temperature")
        for name, color, label in (
            ("gated", "#bd3654", "Gate only"),
            ("ordinary", "#32677e", "Ordinary Kalman"),
            ("reacquisition", "#15916d", "Gate + explicit reacquisition"),
        ):
            axis.plot(minutes, [row.estimate for row in histories[name]], color=color,
                      linewidth=1.6, label=label)
        events = [row for row in histories["reacquisition"] if row.recovery_action != "none"]
        axis.scatter([row.timestamp_s / 60 for row in events], [row.estimate for row in events],
                     color="#15916d", marker="o", s=22, zorder=4, label="Recorded reinitialization")
        axis.set(xlim=(8.5, 17.4), xlabel="Elapsed recorded time (minutes)", ylabel="Motor temperature (°C)")
        axis.set_title("Explicit recovery on the previously observed SKAB failure", loc="left", weight="bold")
        axis.grid(alpha=0.18)
        axis.legend(fontsize=8)
        fig.text(0.01, -0.04,
                 "Development regression, not a new holdout. Recorded measurements are not clean physical truth.\n"
                 "SKAB valve1/0.csv • Katser & Kozitsin (2020) • External dataset terms apply.",
                 fontsize=8, color="#506075")
        fig.savefig(output_dir / "recovery.png", dpi=180, bbox_inches="tight")
        plt.close(fig)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plot", action="store_true", help="Requires optional matplotlib")
    parser.add_argument("--export-replay", action="store_true", help="Writes externally licensed per-row measurements locally")
    args = parser.parse_args()
    if args.download:
        download_dataset(args.archive)
    result = run(args.archive, args.output_dir, with_plot=args.plot, export_replay=args.export_replay)
    print(json.dumps(result["methods"], indent=2))


if __name__ == "__main__":
    main()
