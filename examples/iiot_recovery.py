"""Demonstrate explicit scalar-sensor reacquisition on a synthetic trace.

    python examples/iiot_recovery.py
    python examples/iiot_recovery.py --output-dir /tmp/sensor-recovery

The default prints a JSON summary and writes no files. The trace contains an
isolated spike, a sustained level change, and missing readings. Reference values
and event labels are used only for reporting; estimators receive timestamp and
measurement alone. This is a behavior example, not an industrial benchmark.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from filterpy_rust import ReacquisitionPolicy, ScalarSensorFilter, __version__


MODEL = {
    "process_variance_rate": 0.002,  # kPa squared per second
    "measurement_variance": 0.04,  # kPa squared; an assumed model parameter
    "stale_after_s": 2.0,
    "max_mahalanobis_squared": 9.0,
}


def make_policy() -> ReacquisitionPolicy:
    """Return illustrative application settings, not library defaults."""
    return ReacquisitionPolicy(
        min_rejections=5,
        min_duration_s=2.0,
        max_gap_s=0.75,
        max_measurement_span=0.5,  # kPa, in the same units as observations
    )


def make_trace() -> tuple[list[dict], dict]:
    """Create a fully specified fixture, independent of estimator outputs."""
    noise_pattern = (0.0, 0.02, -0.01, 0.01, -0.02)
    rows = []
    for index in range(61):
        timestamp = index * 0.5
        reference = 50.0 if timestamp < 12.0 else 53.0
        is_spike = timestamp == 5.0
        is_missing = 18.0 <= timestamp < 23.0
        reading = reference + noise_pattern[index % len(noise_pattern)]
        if is_spike:
            reading += 7.0
        rows.append({
            "timestamp_s": timestamp,
            "measurement_kpa": None if is_missing else reading,
            "reference_kpa": reference,
            "injected_spike": is_spike,
            "scheduled_missing": is_missing,
        })
    return rows, {
        "kind": "fully synthetic deterministic pressure trace",
        "duration_s": 30.0,
        "sample_interval_s": 0.5,
        "reference_before_step_kpa": 50.0,
        "reference_after_step_kpa": 53.0,
        "step_timestamp_s": 12.0,
        "spike_timestamp_s": 5.0,
        "spike_size_kpa": 7.0,
        "missing_interval_s": [18.0, 23.0],
        "additive_pattern_kpa": list(noise_pattern),
        "noise_note": "A fixed repeating perturbation, not sampled Gaussian noise.",
    }


def replay(samples: list[dict]) -> list[dict]:
    """Feed identical timestamp/measurement pairs to independent estimators."""
    filters = {
        "gated": ScalarSensorFilter(**MODEL),
        "reacquisition": ScalarSensorFilter(**MODEL, recovery=make_policy()),
    }
    rows = []
    for sample in samples:
        outputs = {
            name: asdict(sensor.observe(sample["timestamp_s"], sample["measurement_kpa"]))
            for name, sensor in filters.items()
        }
        rows.append({**sample, "methods": outputs})
    return rows


def maximum_available(values) -> float | None:
    available = [value for value in values if value is not None]
    return max(available) if available else None


def summarize(rows: list[dict], trace: dict) -> dict:
    """Describe update behavior using the reference only in this scorer."""
    methods = {}
    for name in ("gated", "reacquisition"):
        outputs = [row["methods"][name] for row in rows]
        recovery_events = [
            {
                "timestamp_s": row["timestamp_s"],
                "measurement_kpa": row["measurement_kpa"],
                "estimate_kpa": output["estimate"],
                "original_update_status": output["update_status"],
                "original_mahalanobis_squared": output["mahalanobis_squared"],
                "recovery_action": output["recovery_action"],
                "recovery_reason": output["recovery_reason"],
                "recovery_rejections": output["recovery_rejections"],
                "estimate_age_before_update_s": output["estimate_age_before_update_s"],
                "health_after_update": output["health"],
            }
            for row, output in zip(rows, outputs)
            if output["recovery_action"] != "none"
        ]
        spike = next(output for row, output in zip(rows, outputs) if row["injected_spike"])
        step_time = trace["step_timestamp_s"]
        target = trace["reference_before_step_kpa"] + 0.9 * (
            trace["reference_after_step_kpa"] - trace["reference_before_step_kpa"]
        )
        crossings = [
            row["timestamp_s"] - step_time
            for row, output in zip(rows, outputs)
            if row["timestamp_s"] >= step_time
            and output["estimate"] is not None and output["estimate"] >= target
        ]
        methods[name] = {
            "update_status_counts": dict(Counter(output["update_status"] for output in outputs)),
            "freshness_counts": dict(Counter(output["health"]["freshness"] for output in outputs)),
            "max_estimate_age_s": maximum_available(
                output["health"]["estimate_age_s"] for output in outputs
            ),
            "max_estimate_age_before_update_s": maximum_available(
                output["estimate_age_before_update_s"] for output in outputs
            ),
            "max_accepted_update_age_s": maximum_available(
                output["health"]["accepted_update_age_s"] for output in outputs
            ),
            "max_rejections_since_acceptance": max(
                output["health"]["rejections_since_acceptance"] for output in outputs
            ),
            "isolated_spike": {
                "update_status": spike["update_status"],
                "mahalanobis_squared": spike["mahalanobis_squared"],
                "recovery_action": spike["recovery_action"],
            },
            "first_90_percent_step_crossing_delay_s": crossings[0] if crossings else None,
            "recovery_events": recovery_events,
            "final_health": outputs[-1]["health"],
        }
    return {
        "filterpy_rust_version": __version__,
        "trace": trace,
        "sample_count": len(rows),
        "model": MODEL,
        "reacquisition_policy": asdict(make_policy()),
        "methods": methods,
        "interpretation": [
            "Reference values and labels are used only for reporting, never as estimator inputs.",
            "The perturbation and process step are constructed; these are not field accuracy results.",
            "An isolated rejected reading does not satisfy this reacquisition policy.",
            "A coherent sustained sensor bias could also satisfy the same policy.",
            "Recovery preserves the rejected status and NIS, then explicitly reinitializes from that reading.",
            "Estimate age includes initialization/recovery; accepted-update age records ordinary corrections only.",
            "Ages use event timestamps, not computation or network delay.",
            "A first 90-percent crossing is a descriptive response measure, not settling time.",
        ],
    }


def write_outputs(directory: Path, rows: list[dict], summary: dict) -> None:
    configuration = {
        "gated": {**MODEL, "recovery": None},
        "reacquisition": {**MODEL, "recovery": asdict(make_policy())},
    }
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"), allow_nan=False)
    manifest = {
        "format": "fliterrs-scalar-recovery-example-v1",
        "filterpy_rust_version": __version__,
        "units": {"timestamp": "s", "measurement": "kPa", "variance": "kPa^2"},
        "configuration": configuration,
        "configuration_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "trace": summary["trace"],
        "reference_policy": "Reference pressure and injected-event labels are scoring-only fields.",
        "replay": "Feed timestamp_s and measurement_kpa to each configured filter in file order.",
    }
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "recovery_replay.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    for name, value in (("recovery_manifest.json", manifest), ("recovery_summary.json", summary)):
        (directory / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Write optional local JSONL, configuration and summary files")
    args = parser.parse_args()
    samples, trace = make_trace()
    rows = replay(samples)
    summary = summarize(rows, trace)
    if args.output_dir is not None:
        write_outputs(args.output_dir, rows, summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
