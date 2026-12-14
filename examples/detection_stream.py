"""Estimate 2D motion from one already-associated detection stream.

Run with no arguments for seeded synthetic measurements, or supply --input-csv.
See docs/TRACKING.md for the CSV schema, model, and evaluation assumptions.
Only NumPy and the installed filterpy-rust package are required.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from filterpy_rust import Q_continuous_white_noise, StreamingKalmanFilter


DEFAULT_SEED = 20261214
# The 99% chi-squared quantile for two measurement dimensions. Its nominal
# coverage assumes a calibrated linear Gaussian model; it is not a guarantee.
DEFAULT_GATE = -2.0 * math.log(0.01)


@dataclass(frozen=True)
class Observation:
    timestamp_s: float
    x_px: float | None
    y_px: float | None
    reference_x_px: float | None = None
    reference_y_px: float | None = None


@dataclass(frozen=True)
class ReplayConfig:
    measurement_std_px: float = 2.0
    acceleration_spectral_density: float = 4.0
    initial_velocity_std_px_s: float = 30.0
    max_mahalanobis_squared: float | None = DEFAULT_GATE

    def validate(self) -> None:
        for name in ("measurement_std_px", "initial_velocity_std_px_s"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0 or not math.isfinite(value * value):
                raise ValueError(f"{name} must have a finite positive variance")
        value = self.acceleration_spectral_density
        if not math.isfinite(value) or value < 0:
            raise ValueError("acceleration_spectral_density must be finite and nonnegative")
        value = self.max_mahalanobis_squared
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError("max_mahalanobis_squared must be finite and nonnegative")


def _finite_number(text: str | None, name: str, line: int) -> float:
    try:
        value = float(text or "")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"CSV line {line}: {name} must be a number") from exc
    if not math.isfinite(value):
        raise ValueError(f"CSV line {line}: {name} must be finite")
    return value


def _coordinate_pair(row: dict, names: tuple[str, str], line: int) -> tuple:
    values = tuple((row.get(name) or "").strip() for name in names)
    if values == ("", ""):
        return None, None
    if "" in values:
        raise ValueError(
            f"CSV line {line}: {names[0]} and {names[1]} must both be present or blank"
        )
    return tuple(_finite_number(value, name, line) for name, value in zip(names, values))


def read_observations(path: str | Path) -> list[Observation]:
    """Read one associated trajectory; blank coordinate pairs mean missing."""
    with Path(path).open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)):
            raise ValueError("CSV headers must be unique")
        required = {"timestamp_s", "x_px", "y_px"}
        if not required.issubset(fields):
            raise ValueError("CSV requires timestamp_s,x_px,y_px headers")
        reference_fields = {"reference_x_px", "reference_y_px"}
        if reference_fields.intersection(fields) and not reference_fields.issubset(fields):
            raise ValueError("CSV reference_x_px and reference_y_px headers must appear together")
        observations = []
        for row in reader:
            line = reader.line_num
            if None in row:
                raise ValueError(f"CSV line {line}: more fields than the header")
            timestamp = _finite_number(row["timestamp_s"], "timestamp_s", line)
            x, y = _coordinate_pair(row, ("x_px", "y_px"), line)
            reference_x, reference_y = _coordinate_pair(
                row, ("reference_x_px", "reference_y_px"), line
            )
            observations.append(Observation(timestamp, x, y, reference_x, reference_y))
    validate_observations(observations)
    return observations


def validate_observations(observations: Sequence[Observation]) -> None:
    """Validate the entire replay before constructing or advancing a filter."""
    if not observations:
        raise ValueError("the stream must contain at least one observation")
    previous_time = None
    for index, observation in enumerate(observations):
        timestamp = observation.timestamp_s
        if not math.isfinite(timestamp):
            raise ValueError(f"observation {index}: timestamp_s must be finite")
        if previous_time is not None:
            dt = timestamp - previous_time
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("timestamps must be strictly increasing with finite intervals")
        previous_time = timestamp
        for names in (("x_px", "y_px"), ("reference_x_px", "reference_y_px")):
            values = tuple(getattr(observation, name) for name in names)
            if all(value is None for value in values):
                continue
            if any(value is None for value in values):
                raise ValueError(
                    f"observation {index}: {names[0]} and {names[1]} "
                    "must both be present or missing"
                )
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"observation {index}: {names[0]} and {names[1]} must be finite")
    if observations[0].x_px is None:
        raise ValueError("the first row must contain a measurement to initialize position")


def make_synthetic_stream(
    *, seed: int = DEFAULT_SEED, steps: int = 120, measurement_std_px: float = 2.0
) -> list[Observation]:
    """Generate a constant-velocity path, missing samples and one displacement."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 24:
        raise ValueError("steps must be an integer of at least 24")
    if not math.isfinite(measurement_std_px) or measurement_std_px <= 0:
        raise ValueError("measurement_std_px must be finite and positive")
    rng = np.random.default_rng(seed)
    timestamps = np.r_[0.0, np.cumsum(rng.uniform(0.04, 0.12, steps - 1))]
    truth = np.column_stack((160.0 + 18.0 * timestamps, 120.0 - 6.0 * timestamps))
    measurements = truth + rng.normal(0.0, measurement_std_px, size=truth.shape)
    measurements[steps // 2] += [80.0, -60.0]
    missing = set(range(steps // 3, steps // 3 + 4))
    return [
        Observation(
            float(timestamp),
            None if index in missing else float(measurements[index, 0]),
            None if index in missing else float(measurements[index, 1]),
            float(truth[index, 0]),
            float(truth[index, 1]),
        )
        for index, timestamp in enumerate(timestamps)
    ]


def process_model(dt: float, spectral_density: float) -> tuple[np.ndarray, np.ndarray]:
    """Continuous white acceleration model, ordered [x, vx, y, vy]."""
    transition = np.kron(np.eye(2), np.array([[1.0, dt], [0.0, 1.0]]))
    covariance = Q_continuous_white_noise(
        2, dt=dt, spectral_density=spectral_density, block_size=2, order_by_dim=True
    )
    return transition, covariance


def _result_row(
    observation: Observation, state: np.ndarray, covariance: np.ndarray,
    status: str, mahalanobis_squared: float | None,
) -> dict:
    return {
        **asdict(observation),
        "status": status,
        "mahalanobis_squared": mahalanobis_squared,
        "estimated_x_px": float(state[0]),
        "estimated_y_px": float(state[2]),
        "velocity_x_px_s": float(state[1]),
        "velocity_y_px_s": float(state[3]),
        "variance_x_px2": float(covariance[0, 0]),
        "variance_y_px2": float(covariance[2, 2]),
        "covariance_xy_px2": float(covariance[0, 2]),
    }


def _reference_metrics(rows: list[dict]) -> dict:
    # References are used only here, after filtering. RMSE is Euclidean position
    # error, sqrt(mean(dx**2 + dy**2)), with matched rows for raw/filter comparison.
    observed = [
        row for row in rows
        if row["reference_x_px"] is not None and row["x_px"] is not None
    ]
    missing = [
        row for row in rows
        if row["reference_x_px"] is not None and row["x_px"] is None
    ]

    def rmse(samples: list[dict], x_name: str, y_name: str) -> float | None:
        if not samples:
            return None
        errors = np.array([
            [row[x_name] - row["reference_x_px"], row[y_name] - row["reference_y_px"]]
            for row in samples
        ])
        # hypot avoids squaring large coordinate errors before taking a root.
        distances = np.hypot(errors[:, 0], errors[:, 1])
        scale = float(np.max(distances))
        return 0.0 if scale == 0 else float(scale * np.sqrt(np.mean((distances / scale) ** 2)))

    return {
        "observed_reference_samples": len(observed),
        "raw_position_rmse_px_on_observed_samples": rmse(observed, "x_px", "y_px"),
        "filtered_position_rmse_px_on_observed_samples": rmse(
            observed, "estimated_x_px", "estimated_y_px"
        ),
        "missing_reference_samples": len(missing),
        "filtered_position_rmse_px_on_missing_samples": rmse(
            missing, "estimated_x_px", "estimated_y_px"
        ),
    }


def replay(
    observations: Sequence[Observation], config: ReplayConfig = ReplayConfig()
) -> tuple[list[dict], dict]:
    """Replay one known object; references never enter the filtering operations."""
    config.validate()
    validate_observations(observations)
    first = observations[0]
    measurement_variance = config.measurement_std_px**2
    velocity_variance = config.initial_velocity_std_px_s**2
    filter_ = StreamingKalmanFilter(
        x=np.array([first.x_px, 0.0, first.y_px, 0.0]),
        P=np.diag([measurement_variance, velocity_variance] * 2),
        F=np.eye(4),
        Q=np.zeros((4, 4)),
        H=np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        R=np.eye(2) * measurement_variance,
    )
    # The first measurement initializes position once. Correcting again with
    # that same value would count it twice and understate initial uncertainty.
    rows = [_result_row(first, filter_.x, filter_.P, "initialized", None)]
    previous_time = first.timestamp_s
    for observation in observations[1:]:
        dt = observation.timestamp_s - previous_time
        transition, covariance = process_model(dt, config.acceleration_spectral_density)
        filter_.set_process_model(transition, covariance)
        filter_.predict()
        measurement = (
            None if observation.x_px is None
            else np.array([observation.x_px, observation.y_px])
        )
        # Candidate scoring is read-only, before deciding whether to correct.
        # update() also returns the score; callers that do not need a separate
        # inspection can omit this query and use that result directly.
        candidate = None if measurement is None else filter_.innovation(measurement)
        result = filter_.update(
            measurement, max_mahalanobis_squared=config.max_mahalanobis_squared
        )
        rows.append(_result_row(
            observation, filter_.x, filter_.P, result.status,
            None if candidate is None else float(candidate.mahalanobis_squared),
        ))
        previous_time = observation.timestamp_s

    statuses = ("initialized", "accepted", "rejected", "missing")
    summary = {
        "example": "associated_detection_stream",
        "samples": len(rows),
        "duration_s": float(observations[-1].timestamp_s - first.timestamp_s),
        "status_counts": {
            status: sum(row["status"] == status for row in rows) for status in statuses
        },
        "configuration": asdict(config),
        "state_order": ["x_px", "velocity_x_px_s", "y_px", "velocity_y_px_s"],
        "reference_metrics": _reference_metrics(rows),
    }
    return rows, summary


def write_results(output_dir: str | Path, rows: list[dict], summary: dict) -> None:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "detection_stream.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "detection_stream.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv", type=Path, help="one already-associated timestamped trajectory"
    )
    parser.add_argument(
        "--output-dir", type=Path, help="write detection_stream.csv and detection_stream.json"
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="synthetic generator seed")
    parser.add_argument("--measurement-std-px", type=float, default=2.0)
    parser.add_argument(
        "--acceleration-spectral-density", type=float, default=4.0,
        help="pixels squared / second cubed",
    )
    parser.add_argument("--initial-velocity-std-px-s", type=float, default=30.0)
    gate = parser.add_mutually_exclusive_group()
    gate.add_argument(
        "--gate-threshold", type=float, default=DEFAULT_GATE,
        help="maximum squared Mahalanobis distance",
    )
    gate.add_argument(
        "--no-gating", action="store_true", help="correct with every available measurement"
    )
    args = parser.parse_args(argv)
    config = ReplayConfig(
        measurement_std_px=args.measurement_std_px,
        acceleration_spectral_density=args.acceleration_spectral_density,
        initial_velocity_std_px_s=args.initial_velocity_std_px_s,
        max_mahalanobis_squared=None if args.no_gating else args.gate_threshold,
    )
    try:
        config.validate()
        if args.input_csv is None:
            observations = make_synthetic_stream(
                seed=args.seed, measurement_std_px=config.measurement_std_px
            )
            source = {
                "kind": "synthetic",
                "seed": args.seed,
                "motion": "constant velocity in image pixels, with irregular sampling",
                "injected_displacement_index": len(observations) // 2,
                "injected_displacement_px": [80.0, -60.0],
            }
        else:
            observations = read_observations(args.input_csv)
            source = {"kind": "csv", "path": str(args.input_csv)}
        rows, summary = replay(observations, config)
        summary["source"] = source
        if args.output_dir is not None:
            write_results(args.output_dir, rows, summary)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
