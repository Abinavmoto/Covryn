"""Replay fully synthetic pressure measurements through causal estimators.

    python examples/iiot_sensor_stream.py
    python examples/iiot_sensor_stream.py --output-dir /tmp/pressure-replay

The default prints a JSON summary and writes no files. Reference pressure is
used only for scoring. The trace includes noise, timestamp jitter, a spike,
missing readings, and a real process step that an innovation gate may reject.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from filterpy_rust import StreamingKalmanFilter, __version__


@dataclass(frozen=True)
class Settings:
    process_variance_rate_kpa2_per_s: float = 0.02
    measurement_std_kpa: float = 0.20
    ema_time_constant_s: float = 0.50
    max_mahalanobis_squared: float = 9.0

    def validate(self) -> None:
        values = asdict(self)
        if not all(math.isfinite(value) for value in values.values()):
            raise ValueError("All settings must be finite")
        if self.process_variance_rate_kpa2_per_s < 0:
            raise ValueError("Process variance rate must be nonnegative")
        if self.measurement_std_kpa <= 0 or self.ema_time_constant_s <= 0:
            raise ValueError("Measurement standard deviation and EMA time constant must be positive")
        if self.max_mahalanobis_squared < 0:
            raise ValueError("The squared Mahalanobis threshold must be nonnegative")


class PressureEstimator:
    """Application adapter: acquisition timestamps, units, and observation age.

    State is pressure in kPa. The random-walk model has F=H=1 and
    Q(dt)=q*dt, with q in kPa^2/s. R is measurement_std_kpa squared.
    The deliberately broad, zero-centered initial prior uses no reference data.
    """

    def __init__(self, settings: Settings, *, gated: bool = False):
        settings.validate()
        self.settings = settings
        self.gated = gated
        self.filter = StreamingKalmanFilter(
            x=np.array([0.0]), P=np.array([[100.0**2]]),
            F=np.array([[1.0]]), Q=np.array([[0.0]]),
            H=np.array([[1.0]]), R=np.array([[settings.measurement_std_kpa**2]]),
        )
        self.last_timestamp_s: float | None = None
        self.last_observed_timestamp_s: float | None = None
        self.last_accepted_timestamp_s: float | None = None
        self.consecutive_rejections = 0

    def observe(self, timestamp_s: float, measurement_kpa: float | None) -> dict:
        timestamp_s = float(timestamp_s)
        # Validate ordering before changing the process model or filter state.
        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite")
        if self.last_timestamp_s is not None and timestamp_s <= self.last_timestamp_s:
            raise ValueError("Acquisition timestamps must be strictly increasing")
        if measurement_kpa is not None:
            measurement_kpa = float(measurement_kpa)
            if not math.isfinite(measurement_kpa):
                raise ValueError("Use None for a missing reading; pressure must otherwise be finite")

        dt = 0.0 if self.last_timestamp_s is None else timestamp_s - self.last_timestamp_s
        if dt > 0.0:
            self.filter.set_process_model(
                np.array([[1.0]]),
                np.array([[self.settings.process_variance_rate_kpa2_per_s * dt]]),
            )
            self.filter.predict()
        result = self.filter.update(
            None if measurement_kpa is None else [measurement_kpa],
            max_mahalanobis_squared=(self.settings.max_mahalanobis_squared if self.gated else None),
        )
        self.last_timestamp_s = timestamp_s
        if measurement_kpa is not None:
            self.last_observed_timestamp_s = timestamp_s
        if result.status == "accepted":
            self.last_accepted_timestamp_s = timestamp_s
            self.consecutive_rejections = 0
        elif result.status == "rejected":
            self.consecutive_rejections += 1
        # Missing input is not another rejection and does not erase its history.
        return {
            "measurement_kpa": measurement_kpa,
            "estimate_kpa": float(self.filter.x[0]),
            "variance_kpa2": float(self.filter.P[0, 0]),
            "status": result.status,
            "mahalanobis_squared": result.mahalanobis_squared,
            "last_observation_age_s": (
                None if self.last_observed_timestamp_s is None
                else timestamp_s - self.last_observed_timestamp_s
            ),
            "last_accepted_observation_age_s": (
                None if self.last_accepted_timestamp_s is None
                else timestamp_s - self.last_accepted_timestamp_s
            ),
            "consecutive_rejections": self.consecutive_rejections,
        }


def make_trace(seed: int, measurement_std_kpa: float) -> tuple[list[dict], dict]:
    """Generate a test fixture; this is not data from an instrument or plant."""
    rng = np.random.default_rng(seed)
    times = np.concatenate(([0.0], np.cumsum(rng.uniform(0.08, 0.12, 1200))))
    times = times[times <= 90.0]
    step_time_s, step_size_kpa = 45.0, 1.5
    reference = 50.0 + 0.8 * np.clip((times - 10.0) / 10.0, 0.0, 1.0)
    reference = reference + (times >= step_time_s) * step_size_kpa
    readings = reference + rng.normal(0.0, measurement_std_kpa, size=len(times))
    spike_index = int(np.argmin(np.abs(times - 25.0)))
    readings[spike_index] += 5.0
    scheduled_gap = (times >= 30.0) & (times < 34.0)
    missing = scheduled_gap | (rng.random(len(times)) < 0.02)
    missing[0] = missing[spike_index] = False
    rows = []
    for i, timestamp in enumerate(times):
        phase = ("initial_plateau" if timestamp < 10.0 else "ramp" if timestamp < 20.0
                 else "pre_step_plateau" if timestamp < step_time_s else "post_step_plateau")
        rows.append({
            "timestamp_s": float(timestamp),
            "reference_kpa": float(reference[i]),
            "measurement_kpa": None if missing[i] else float(readings[i]),
            "phase": phase,
            "injected_spike": bool(i == spike_index),
            "scheduled_gap": bool(scheduled_gap[i]),
        })
    return rows, {
        "kind": "fully synthetic pressure trace",
        "seed": seed,
        "duration_s": float(times[-1]),
        "nominal_sample_interval_s": 0.10,
        "sample_interval_range_s": [0.08, 0.12],
        "measurement_noise": "independent zero-mean Gaussian, plus one labeled +5 kPa spike",
        "measurement_std_kpa": measurement_std_kpa,
        "scheduled_missing_interval_s": [30.0, 34.0],
        "additional_missing_probability": 0.02,
        "true_step_time_s": step_time_s,
        "true_step_size_kpa": step_size_kpa,
        "pre_step_level_kpa": 50.8,
    }


def replay(samples: list[dict], settings: Settings) -> list[dict]:
    """Compare equal-input causal estimators; the reference never enters a filter."""
    plain = PressureEstimator(settings)
    gated = PressureEstimator(settings, gated=True)
    ema = None
    ema_last_observation_time = None
    results = []
    for sample in samples:
        timestamp = sample["timestamp_s"]
        measurement = sample["measurement_kpa"]
        a = plain.observe(timestamp, measurement)
        b = gated.observe(timestamp, measurement)
        if measurement is not None:
            if ema is None:
                ema = measurement
            else:
                elapsed = timestamp - ema_last_observation_time
                weight = -math.expm1(-elapsed / settings.ema_time_constant_s)
                ema += weight * (measurement - ema)
            ema_last_observation_time = timestamp
        row = dict(sample)
        row["measurement_available"] = measurement is not None
        row["ema_kpa"] = ema
        for prefix, output in [("plain", a), ("gated", b)]:
            for name, value in output.items():
                if name != "measurement_kpa":
                    row[f"{prefix}_{name}"] = value
        results.append(row)
    return results


def summarize(rows: list[dict], trace: dict, settings: Settings) -> dict:
    times = np.array([row["timestamp_s"] for row in rows])
    reference = np.array([row["reference_kpa"] for row in rows])
    observed = np.array([row["measurement_kpa"] is not None for row in rows])
    clean_steady = observed & (((times >= 5.0) & (times < 10.0))
                               | ((times >= 36.0) & (times < 43.0)) | (times >= 70.0))
    step_window = (times >= trace["true_step_time_s"]) & (times < trace["true_step_time_s"] + 2.0)
    columns = {"raw": "measurement_kpa", "ema": "ema_kpa",
               "plain_kalman": "plain_estimate_kpa", "gated_kalman": "gated_estimate_kpa"}
    accuracy, step = {}, {}
    target = trace["pre_step_level_kpa"] + 0.9 * trace["true_step_size_kpa"]
    for name, column in columns.items():
        values = np.array([np.nan if row[column] is None else row[column] for row in rows])
        available = np.isfinite(values)
        common = observed & available
        clean = clean_steady & available
        error = values - reference
        accuracy[name] = {
            "observed_sample_count": int(common.sum()),
            "observed_rmse_kpa": float(np.sqrt(np.mean(error[common] ** 2))),
            "clean_steady_sample_count": int(clean.sum()),
            "clean_steady_rmse_kpa": float(np.sqrt(np.mean(error[clean] ** 2))),
            "clean_steady_bias_kpa": float(np.mean(error[clean])),
            "clean_steady_error_std_kpa": float(np.std(error[clean])),
        }
        if name != "raw":
            accuracy[name]["all_steps_rmse_kpa"] = float(np.sqrt(np.mean(error[available] ** 2)))
        crossings = np.flatnonzero(available & (times >= trace["true_step_time_s"]) & (values >= target))
        step[name] = {
            "first_90_percent_crossing_delay_s": (
                None if not len(crossings) else float(times[crossings[0]] - trace["true_step_time_s"])
            ),
            "first_two_seconds_mae_kpa": float(np.mean(np.abs(error[step_window & available]))),
        }

    diagnostics = {}
    for prefix in ["plain", "gated"]:
        states = [row[f"{prefix}_status"] for row in rows]
        variance = np.array([row[f"{prefix}_variance_kpa2"] for row in rows])
        estimates = np.array([row[f"{prefix}_estimate_kpa"] for row in rows])
        diagnostics[prefix] = {
            "status_counts": {status: states.count(status) for status in ["accepted", "missing", "rejected"]},
            "max_consecutive_rejections": max(row[f"{prefix}_consecutive_rejections"] for row in rows),
            "max_accepted_observation_age_s": max(
                row[f"{prefix}_last_accepted_observation_age_s"] or 0.0 for row in rows
            ),
            "empirical_fraction_within_1_96_std": float(np.mean(
                np.abs(estimates - reference) <= 1.96 * np.sqrt(variance)
            )),
            "spike_update_status": next(row[f"{prefix}_status"] for row in rows if row["injected_spike"]),
            "rejected_observations_in_first_two_seconds_of_true_step": sum(
                states[i] == "rejected" for i in np.flatnonzero(step_window)
            ),
        }
    return {
        "filterpy_rust_version": __version__,
        "data": trace,
        "sample_count": len(rows),
        "units": {"pressure": "kPa", "time": "s", "covariance": "kPa^2"},
        "model": {
            "state": ["pressure_kpa"], "F": [[1.0]], "H": [[1.0]],
            "Q_rule": "process_variance_rate_kpa2_per_s * elapsed_acquisition_seconds",
            "R_rule": "measurement_std_kpa ** 2",
            "initial_x_kpa": 0.0, "initial_P_kpa2": 100.0**2,
            "settings": asdict(settings),
        },
        "accuracy": accuracy,
        "true_step_response": step,
        "diagnostics": diagnostics,
        "interpretation": [
            "The reference is used only for scoring; all estimators see the same raw observations.",
            "Observed RMSE compares the same available samples, including the injected spike.",
            "All-steps RMSE includes missing intervals; raw readings have no estimate there.",
            "The clean-steady windows are [5,10), [36,43), and [70,end] seconds.",
            "Step delay is the first 90% crossing, not settling time; noise can cause early crossings.",
            "A rejected update is a model/gate decision, not a diagnosis of a sensor fault.",
            "The ramp and true step deliberately violate the random-walk mean model; covariance coverage is empirical, not a calibration guarantee.",
            "Observation ages use acquisition timestamps; they do not measure transport or processing latency.",
            "This example is an estimation experiment, not a throughput benchmark or hardware validation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--output-dir", type=Path, help="Write CSV and JSON here; omitted means JSON to stdout only")
    parser.add_argument("--process-noise-rate", type=float, default=0.02, help="Random-walk variance rate, kPa^2/s")
    parser.add_argument("--measurement-std", type=float, default=0.20, help="Simulated measurement noise standard deviation, kPa")
    parser.add_argument("--ema-time-constant", type=float, default=0.50, help="EMA time constant, seconds")
    parser.add_argument("--gate-threshold", type=float, default=9.0, help="Squared Mahalanobis threshold for the gated comparison only")
    args = parser.parse_args()
    settings = Settings(args.process_noise_rate, args.measurement_std,
                        args.ema_time_constant, args.gate_threshold)
    try:
        settings.validate()
    except ValueError as error:
        parser.error(str(error))
    samples, trace = make_trace(args.seed, settings.measurement_std_kpa)
    rows = replay(samples, settings)
    summary = summarize(rows, trace, settings)
    payload = json.dumps(summary, indent=2, allow_nan=False)
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "pressure_replay.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.output_dir / "pressure_summary.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
