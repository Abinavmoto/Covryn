"""Reproducible, causal IIoT evaluation on the external SKAB Kaggle dataset.

Run with an installed FliterRs wheel, NumPy and FilterPy 1.4.5. Optional plots
need matplotlib. Dataset labels are evaluation-only. No detector, model
training, pandas or neural runtime is required.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

from filterpy_rust import StreamingKalmanFilter

try:
    from .iiot_skab_data import CHANNEL_UNITS, DATASET_SHA256, Recording, download_dataset, load_recordings, manifest
except ImportError:
    from iiot_skab_data import CHANNEL_UNITS, DATASET_SHA256, Recording, download_dataset, load_recordings, manifest


HERE = Path(__file__).resolve().parent
METHODS = ("sample_hold", "ema", "kalman", "gated_kalman")


@dataclass(frozen=True)
class Settings:
    measurement_variance: float
    process_variance_per_s: float
    ema_time_constant_s: float
    gate_nis_threshold: float = 9.0

    def validate(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("Settings must be finite")
        if self.measurement_variance <= 0 or self.ema_time_constant_s <= 0:
            raise ValueError("Measurement variance and EMA time constant must be positive")
        if self.process_variance_per_s < 0 or self.gate_nis_threshold < 0:
            raise ValueError("Process variance and gate threshold must be nonnegative")


def validate_stream(timestamps, values):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if timestamps.ndim != 1 or values.shape != timestamps.shape or not len(timestamps):
        raise ValueError("A stream needs nonempty, equal-length one-dimensional arrays")
    if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing")
    if np.any(np.isinf(values)):
        raise ValueError("Infinite sensor values are invalid; NaN represents a missing observation")
    return timestamps, values


def replay(timestamps, values, settings, method="kalman", *, engine="rust", reuse_model=True):
    """Return causal forecasts and posterior state; no reference/labels accepted.

    Initialization consumes the first finite observation exactly once. The
    first forecast is unavailable. Missing prefixes stay unavailable. A
    timestamp gap increases Q; no invented measurements fill that interval.
    """
    settings.validate()
    t, z = validate_stream(timestamps, values)
    if method not in METHODS or engine not in ("rust", "filterpy"):
        raise ValueError("Unknown method or implementation")
    if engine == "filterpy" and method == "gated_kalman":
        raise ValueError("The runtime reference compares ungated Kalman equations")
    n = len(t)
    out = {key: np.full(n, np.nan) for key in ("forecast", "estimate", "variance", "nis", "accepted_age_s")}
    # 0 missing; 1 accepted; 2 rejected; 3 first-observation initialization.
    out["status"] = np.zeros(n, dtype=np.int8)
    f = None
    estimate = None
    last_accepted = last_observed = previous_time = None
    cached_dt = None
    F = np.ones((1, 1))
    Q = np.zeros((1, 1))
    H = np.ones((1, 1))
    R = np.array([[settings.measurement_variance]])
    model_updates = 0
    for i, (now, measurement) in enumerate(zip(t, z)):
        finite = math.isfinite(measurement)
        if estimate is None:
            if not finite:
                continue
            estimate = float(measurement)
            if method in ("kalman", "gated_kalman"):
                if engine == "rust":
                    f = StreamingKalmanFilter(x=[estimate], P=R, F=F, Q=Q, H=H, R=R)
                else:
                    from filterpy.kalman import KalmanFilter
                    f = KalmanFilter(dim_x=1, dim_z=1)
                    f.x = np.array([estimate])
                    f.P, f.F, f.Q, f.H, f.R = R.copy(), F.copy(), Q.copy(), H.copy(), R.copy()
                out["variance"][i] = settings.measurement_variance
            out["estimate"][i] = estimate
            out["status"][i] = 3
            out["accepted_age_s"][i] = 0.0
            last_accepted = last_observed = previous_time = now
            continue
        dt = float(now - previous_time)
        if method in ("kalman", "gated_kalman"):
            if not reuse_model or cached_dt != dt:
                Q[0, 0] = settings.process_variance_per_s * dt
                if engine == "rust":
                    f.set_process_model(F, Q)
                else:
                    f.Q = Q.copy()
                cached_dt = dt
                model_updates += 1
            f.predict()
            out["forecast"][i] = float(f.x[0])
            observation = [float(measurement)] if finite else None
            if engine == "rust":
                result = f.update(observation, max_mahalanobis_squared=(
                    settings.gate_nis_threshold if method == "gated_kalman" else None))
                status = {"missing": 0, "accepted": 1, "rejected": 2}[result.status]
                if result.mahalanobis_squared is not None:
                    out["nis"][i] = result.mahalanobis_squared
            else:
                # Same state/covariance/forecast output contract. The comparator
                # intentionally does not add a gate or custom anomaly detector.
                f.update(observation)
                status = 1 if finite else 0
            estimate = float(f.x[0])
            out["variance"][i] = float(f.P[0, 0])
        else:
            out["forecast"][i] = estimate
            status = 1 if finite else 0
            if finite:
                if method == "sample_hold":
                    estimate = float(measurement)
                else:
                    alpha = -math.expm1(-(now - last_observed) / settings.ema_time_constant_s)
                    estimate += alpha * (float(measurement) - estimate)
        if finite:
            last_observed = now
        if status == 1:
            last_accepted = now
        out["status"][i] = status
        out["estimate"][i] = estimate
        out["accepted_age_s"][i] = now - last_accepted
        previous_time = now
    out["model_updates"] = model_updates
    return out


def slice_recording(recording, start, stop, name):
    t = recording.timestamps[start:stop]
    return Recording(name=name, timestamps=t - t[0],
                     values={k: v[start:stop] for k, v in recording.values.items()},
                     anomaly=None if recording.anomaly is None else recording.anomaly[start:stop],
                     changepoint=None if recording.changepoint is None else recording.changepoint[start:stop],
                     absolute_start=str(np.datetime64(recording.absolute_start) + np.timedelta64(int(t[0]), "s")))


def calibration(fit, validation, channel, protocol):
    """Fit a variance proxy, then tune on a disjoint chronological segment."""
    values = fit.values[channel]
    d = np.diff(values)
    d = d[np.isfinite(d)]
    centered = d - np.median(d)
    sigma_difference = float(np.median(np.abs(centered)) / 0.6744897501960817)
    r = sigma_difference ** 2 / 2.0
    source = "MAD of first differences / (0.67448975 * sqrt(2))"
    if r == 0:
        r = float(np.var(d) / 2.0)
        source = "variance of first differences / 2; MAD was zero (quantization)"
    floor = (max(1.0, abs(float(np.nanmedian(values)))) * 1e-6) ** 2
    r = max(r, floor)
    nominal_dt = float(np.median(np.diff(fit.timestamps)))
    mask = validation.timestamps >= protocol["warmup_seconds"]
    candidates = []
    for ratio in protocol["q_over_r_per_second_candidates"]:
        a = ratio * nominal_dt
        steady_gain = 2.0 * a / (math.sqrt(a * a + 4.0 * a) + a)
        tau = -nominal_dt / math.log1p(-steady_gain)
        config = Settings(r, ratio * r, tau, protocol["gate_nis_threshold"])
        scores = {}
        for method in ("kalman", "ema"):
            pred = replay(validation.timestamps, validation.values[channel], config, method)["forecast"]
            finite = mask & np.isfinite(pred) & np.isfinite(validation.values[channel])
            scores[method] = float(np.mean((pred[finite] - validation.values[channel][finite]) ** 2))
        candidates.append({"q_over_r_per_s": ratio, "ema_tau_s": tau, "validation_mse": scores})
    k = min(candidates, key=lambda c: c["validation_mse"]["kalman"])
    e = min(candidates, key=lambda c: c["validation_mse"]["ema"])
    settings = Settings(r, k["q_over_r_per_s"] * r, e["ema_tau_s"], protocol["gate_nis_threshold"])
    return settings, {"settings": asdict(settings), "unit": CHANNEL_UNITS[channel],
                      "variance_proxy_method": source, "variance_floor": floor,
                      "candidates": candidates, "nominal_fit_dt_s": nominal_dt,
                      "interpretation": "Model variance proxy includes sensor variation and process dynamics; not calibrated instrument uncertainty."}


def fingerprint_keys(recording):
    # Use all sensor values and the recorded absolute second. This identifies
    # duplicate measurements across files, without consulting anomaly labels.
    base = int(np.datetime64(recording.absolute_start, "s").astype(np.int64))
    columns = sorted(recording.values)
    for i, offset in enumerate(recording.timestamps):
        yield (base + int(offset),) + tuple(
            None if np.isnan(recording.values[c][i]) else float(recording.values[c][i])
            for c in columns)


def canonical_masks(recordings):
    seen = set()
    masks = {}
    duplicates = {}
    for recording in sorted(recordings, key=lambda r: r.name):
        mask = np.ones(len(recording.timestamps), dtype=bool)
        for i, key in enumerate(fingerprint_keys(recording)):
            if key in seen:
                mask[i] = False
            seen.add(key)
        masks[recording.name] = mask
        duplicates[recording.name] = int((~mask).sum())
    return masks, duplicates


def ambiguous_label_keys(recordings):
    """Find repeated measurements assigned inconsistent evaluation annotations."""
    first_labels, ambiguous = {}, set()
    for record in recordings:
        if record.anomaly is None:
            continue
        for i, key in enumerate(fingerprint_keys(record)):
            labels = (int(record.anomaly[i]), int(record.changepoint[i]))
            if key in first_labels and first_labels[key] != labels:
                ambiguous.add(key)
            first_labels.setdefault(key, labels)
    return ambiguous


def longest_run(mask):
    best = current = 0
    for value in mask:
        current = current + 1 if value else 0
        best = max(best, current)
    return best


def stats(recording, channel, output, warmup_seconds, score_mask=None, label_mask=None):
    t, y = recording.timestamps, recording.values[channel]
    mask = (t >= warmup_seconds) & np.isfinite(y) & np.isfinite(output["forecast"])
    if score_mask is not None:
        mask &= score_mask
    error = output["forecast"] - y
    estimate = output["estimate"]
    postmask = mask & np.isfinite(estimate)
    adjacent = postmask[1:] & postmask[:-1]
    change = np.diff(estimate) / np.diff(t)
    status = output["status"]
    rejected = status == 2
    labels = np.zeros(len(y), dtype=bool) if recording.anomaly is None else recording.anomaly.astype(bool)
    unambiguous = np.ones(len(y), dtype=bool) if label_mask is None else label_mask
    normal = mask & ~labels & unambiguous
    anomaly = mask & labels & unambiguous
    result = {
        "scored_count": int(mask.sum()), "forecast_squared_error_sum": float(np.sum(error[mask] ** 2)),
        "forecast_absolute_error_sum": float(np.sum(np.abs(error[mask]))),
        "forecast_rmse": float(np.sqrt(np.mean(error[mask] ** 2))) if mask.any() else None,
        "forecast_mae": float(np.mean(np.abs(error[mask]))) if mask.any() else None,
        "output_vs_observation_rmse": float(np.sqrt(np.mean((estimate[postmask] - y[postmask]) ** 2))) if postmask.any() else None,
        "output_change_rms_per_s": float(np.sqrt(np.mean(change[adjacent] ** 2))) if adjacent.any() else None,
        "normal_scored_count": int(normal.sum()), "anomaly_scored_count": int(anomaly.sum()),
        "ambiguous_label_scored_count": int((mask & ~unambiguous).sum()),
        "normal_rejected_count": int((rejected & normal).sum()), "anomaly_rejected_count": int((rejected & anomaly).sum()),
        "max_consecutive_rejections": longest_run(rejected),
        "max_accepted_observation_age_s": float(np.nanmax(output["accepted_age_s"])),
        "status_counts": {name: int((status == code).sum()) for code, name in enumerate(("missing", "accepted", "rejected", "initialized"))},
    }
    return result


def measured_transition(recording, channel, outputs, settings):
    """Descriptive response to the first labeled anomaly, not physical truth."""
    if recording.anomaly is None or not np.any(recording.anomaly):
        return None
    t, y = recording.timestamps, recording.values[channel]
    onset_index = int(np.flatnonzero(recording.anomaly)[0])
    onset = float(t[onset_index])
    pre = (t >= onset - 30) & (t < onset)
    post = (t >= onset + 30) & (t < onset + 60)
    if pre.sum() < 10 or post.sum() < 10:
        return {"onset_s": onset, "eligible": False, "reason": "insufficient recorded samples in fixed comparison windows"}
    baseline, after = float(np.median(y[pre])), float(np.median(y[post]))
    amplitude = after - baseline
    if abs(amplitude) < 3.0 * math.sqrt(settings.measurement_variance):
        return {"onset_s": onset, "eligible": False, "reason": "recorded shift below three fitted proxy standard deviations", "amplitude": amplitude}
    target = baseline + 0.9 * amplitude
    window = (t >= onset) & (t <= onset + 120)
    details = {}
    for method, output in outputs.items():
        above = output["estimate"] >= target if amplitude > 0 else output["estimate"] <= target
        candidates = np.flatnonzero(window)
        crossing = None
        for j in range(len(candidates) - 2):
            indices = candidates[j:j + 3]
            if np.all(above[indices]):
                crossing = float(t[indices[0]] - onset)
                break
        details[method] = {"recorded_90_percent_crossing_delay_s": crossing,
                           "rejected_first_60s": int(np.sum((output["status"] == 2) & (t >= onset) & (t < onset + 60)))}
    return {"onset_s": onset, "eligible": True, "baseline": baseline, "recorded_after_level": after,
            "amplitude": amplitude, "methods": details,
            "definition": "Three consecutive recorded samples past 90% of the observed median shift; 120-second horizon. Not true-state response or an anomaly-detector score."}


def controlled_corruption(recording, channel, settings, protocol, channel_index):
    t = recording.timestamps
    original = recording.values[channel]
    rng = np.random.default_rng(protocol["stress_seed"] + channel_index)
    sigma = math.sqrt(settings.measurement_variance) * protocol["stress_added_noise_std_r_multiple"]
    supplied = original + rng.normal(0.0, sigma, len(original))
    spikes = [len(t) // 4, 3 * len(t) // 4]
    supplied[spikes[0]] += protocol["stress_spike_std_multiple"] * sigma
    supplied[spikes[1]] -= protocol["stress_spike_std_multiple"] * sigma
    block = (t >= t[len(t) // 2]) & (t < t[len(t) // 2] + protocol["stress_block_gap_seconds"])
    missing = (rng.random(len(t)) < protocol["stress_missing_probability"]) | block
    missing[0] = False
    missing[spikes] = False
    supplied[missing] = np.nan
    supplied[0] = original[0]
    outputs = {method: replay(t, supplied, settings, method) for method in METHODS}
    eligible = t >= protocol["warmup_seconds"]
    spike_mask = np.zeros(len(t), dtype=bool)
    spike_mask[spikes] = True
    summaries = {}
    for method, output in outputs.items():
        error = output["estimate"] - original
        summaries[method] = {}
        for name, mask in (("all", eligible), ("missing", eligible & missing), ("spikes", eligible & spike_mask)):
            valid = mask & np.isfinite(error)
            summaries[method][name + "_count"] = int(valid.sum())
            summaries[method][name + "_recorded_reference_rmse"] = float(np.sqrt(np.mean(error[valid] ** 2))) if valid.any() else None
        summaries[method]["rejected_count"] = int(np.sum(output["status"] == 2))
    return {"seed": protocol["stress_seed"] + channel_index, "added_noise_std": sigma,
            "spike_indices": spikes, "missing_count": int(missing.sum()), "block_count": int(block.sum()),
            "settings_policy": "Unchanged settings selected on uncorrupted normal validation data; no stress-specific tuning.",
            "reference": "Original measured recording, not noise-free physical ground truth", "methods": summaries}, supplied, outputs


def benchmark(recordings, settings_by_channel, protocol):
    """Same equations and x/P/forecast outputs; data loading is outside timing."""
    reference_version = importlib.metadata.version("filterpy")
    if reference_version != "1.4.5":
        raise RuntimeError("This recorded performance protocol requires FilterPy 1.4.5")
    selected = {r.name: r for r in recordings}
    variants = ("rust_reuse_model", "rust_set_model_each_step", "filterpy")
    results = {}
    for channel, settings in settings_by_channel.items():
        streams = [selected[name] for name in protocol["benchmark_recordings"]]
        def run(variant):
            return [replay(r.timestamps, r.values[channel], settings, "kalman",
                           engine="filterpy" if variant == "filterpy" else "rust",
                           reuse_model=variant != "rust_set_model_each_step") for r in streams]
        reference = run("filterpy")
        max_error = 0.0
        for variant in variants[:2]:
            candidate = run(variant)
            for expected, actual in zip(reference, candidate):
                for key in ("estimate", "variance", "forecast"):
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-9, atol=1e-10, equal_nan=True)
                    difference = np.abs(actual[key] - expected[key])
                    max_error = max(max_error, float(np.nanmax(difference)))
        timings = {variant: [] for variant in variants}
        rng = np.random.default_rng(1729)
        for _ in range(protocol["benchmark_repetitions"]):
            for variant in rng.permutation(variants):
                started = time.perf_counter_ns()
                run(str(variant))
                timings[str(variant)].append((time.perf_counter_ns() - started) / 1e6)
        n = sum(len(r.timestamps) for r in streams)
        medians = {v: float(np.median(samples)) for v, samples in timings.items()}
        cached = run("rust_reuse_model")
        results[channel] = {"sample_count": n, "raw_elapsed_ms": timings, "median_elapsed_ms": medians,
                            "max_state_covariance_forecast_absolute_error": max_error,
                            "filterpy_over_rust_ratio": medians["filterpy"] / medians["rust_reuse_model"],
                            "uncached_over_cached_rust_ratio": medians["rust_set_model_each_step"] / medians["rust_reuse_model"],
                            "cached_process_model_sets": sum(o["model_updates"] for o in cached),
                            "uncached_process_model_sets": n - len(streams)}
    return {"reference_version": reference_version, "repetitions": protocol["benchmark_repetitions"],
            "scope": "Complete scalar replay loop including constructors, timestamp handling, required forecast/state/covariance/status arrays, Python conversions and model setters; excludes parsing, calibration, plotting and JSON serialization. Plain KF only; no detector or transport.",
            "notes": "Whole-loop timing is not per-update p99, sensor-to-decision latency or hard-real-time evidence. NIS is additionally returned by the Rust public update API; not manually added to FilterPy.",
            "channels": results}


def environment(protocol):
    import filterpy_rust
    from filterpy_rust import _core
    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "filterpy_rust": filterpy_rust.__version__, "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "thread_environment": {name: os.environ.get(name) for name in
                                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
            "filterpy": importlib.metadata.version("filterpy"), "base_commit": commit,
            "source_sha256": {p.name: sha(p) for p in (Path(__file__), HERE / "iiot_skab_data.py")},
            "protocol_canonical_json_sha256": hashlib.sha256(
                json.dumps(protocol, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            "installed_extension_sha256": sha(_core.__file__),
            "installed_streaming_wrapper_sha256": sha(Path(filterpy_rust.__file__).parent / "streaming.py")}


def plot_results(directory, normal, replay_cache, stress_cache, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    channels = results["protocol"]["channels"]
    colors = {"sample_hold": "#94a3b8", "ema": "#e59b19", "kalman": "#167d9a", "gated_kalman": "#bb3e56"}
    labels = {"sample_hold": "Recorded / held", "ema": "EMA", "kalman": "Kalman", "gated_kalman": "Gated Kalman"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    # Fixed, predeclared example: all methods see the same unmodified recording.
    record, all_outputs = replay_cache["valve1/0.csv"]
    for ax, channel in zip(axes, channels):
        for method in METHODS:
            ax.plot(record.timestamps / 60, all_outputs[channel][method]["estimate"], color=colors[method],
                    label=labels[method], lw=1.1, alpha=.85)
        if record.anomaly is not None:
            ax.fill_between(record.timestamps / 60, 0, 1, where=record.anomaly.astype(bool),
                            transform=ax.get_xaxis_transform(), color="#fca5a5", alpha=.15)
        ax.set_ylabel(f"{channel}\n({CHANNEL_UNITS[channel]})")
        ax.grid(alpha=.15)
    axes[0].set_title("SKAB: causal replay of a real valve experiment\nShading: supplied anomaly labels; recorded measurements are not clean physical truth", loc="left", fontsize=13)
    axes[0].legend(ncol=4, frameon=False)
    axes[-1].set_xlabel("Elapsed recorded time (minutes)")
    fig.savefig(directory / "skab_real_replay.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), constrained_layout=True)
    for ax, channel in zip(axes, channels):
        supplied, outputs = stress_cache[channel]
        ax.plot(normal.timestamps / 60, normal.values[channel], "k", lw=1, label="Original recording")
        ax.scatter(normal.timestamps / 60, supplied, color="#94a3b8", s=3, alpha=.45, label="Artificially corrupted input")
        for method in ("ema", "kalman", "gated_kalman"):
            ax.plot(normal.timestamps / 60, outputs[method]["estimate"], color=colors[method], lw=1, label=labels[method])
        ax.set_ylabel(f"{channel}\n({CHANNEL_UNITS[channel]})")
        ax.grid(alpha=.15)
    axes[0].set_title("Controlled corruption of a held-out real recording\nAdded noise, spikes and missing readings; original data is a recorded reference, not physical truth", loc="left", fontsize=13)
    axes[0].legend(ncol=3, frameon=False)
    axes[-1].set_xlabel("Elapsed recorded time (minutes)")
    fig.savefig(directory / "skab_controlled_corruption.png", dpi=170)
    plt.close(fig)
    (directory / "FIGURES_NOTICE.txt").write_text(
        "Figures visualize SKAB v0.9, Kaggle dataset version 1, by Iurii D. Katser and Vyacheslav O. Kozitsin. "
        "DOI:10.34740/KAGGLE/DSV/1693952. Kaggle labels the dataset AGPL-3.0; upstream repository labels GPL-3.0. "
        "These data-derived figures are not a relicense of the dataset under FliterRs's MIT software license.\n")


def export_replay(path, recording, channel_outputs):
    """Optional local audit artifact; upstream measurements retain their license."""
    status_names = ("missing", "accepted", "rejected", "initialized")
    def number(value):
        return float(value) if math.isfinite(value) else None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as stream:
        for i, timestamp in enumerate(recording.timestamps):
            row = {"recording": recording.name, "recorded_elapsed_s": float(timestamp), "channels": {}}
            for channel, methods in channel_outputs.items():
                item = {"unit": CHANNEL_UNITS[channel], "measurement": number(recording.values[channel][i]), "methods": {}}
                for method, output in methods.items():
                    item["methods"][method] = {
                        **{key: number(output[key][i]) for key in
                           ("forecast", "estimate", "variance", "nis", "accepted_age_s")},
                        "status": status_names[int(output["status"][i])],
                    }
                row["channels"][channel] = item
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def run(archive, output_dir, protocol, *, with_benchmark=True, with_plots=True, with_replay=False):
    if protocol["archive_sha256"] != DATASET_SHA256:
        raise ValueError("Protocol archive hash does not identify the pinned dataset")
    recordings = load_recordings(archive)
    by_name = {r.name: r for r in recordings}
    normal = by_name[protocol["normal_recording"]]
    experiments = [r for r in recordings if r.name != normal.name]
    if len(normal.timestamps) != 9401 or len(experiments) != 34:
        raise ValueError("Recording counts differ from the pinned study")
    normal_keys = list(fingerprint_keys(normal))
    experiment_keys = set(key for r in experiments for key in fingerprint_keys(r))
    overlaps = [i for i, key in enumerate(normal_keys) if key in experiment_keys]
    if overlaps != list(range(protocol["normal_test_stop"], len(normal_keys))):
        raise ValueError("Dataset overlap differs from the frozen protocol")
    fit = slice_recording(normal, 0, protocol["normal_fit_stop"], "normal-fit")
    validation = slice_recording(normal, protocol["normal_fit_stop"], protocol["normal_validation_stop"], "normal-validation")
    normal_test = slice_recording(normal, protocol["normal_validation_stop"], protocol["normal_test_stop"], "normal-test")
    configurations, calibration_details = {}, {}
    for channel in protocol["channels"]:
        configurations[channel], calibration_details[channel] = calibration(fit, validation, channel, protocol)
    eval_records = [normal_test] + experiments
    masks, duplicate_counts = canonical_masks(eval_records)
    conflicts = ambiguous_label_keys(eval_records)
    label_masks = {r.name: np.array([key not in conflicts for key in fingerprint_keys(r)]) for r in eval_records}
    per_file, cache, pooled = {}, {}, {}
    for record in eval_records:
        per_file[record.name] = {}
        channel_outputs = {}
        for channel in protocol["channels"]:
            outputs = {method: replay(record.timestamps, record.values[channel], configurations[channel], method) for method in METHODS}
            channel_outputs[channel] = outputs
            per_file[record.name][channel] = {"methods": {}, "transition": measured_transition(record, channel, outputs, configurations[channel])}
            group = "normal_holdout" if record.name == "normal-test" else "experiments"
            for method, output in outputs.items():
                per_file[record.name][channel]["methods"][method] = stats(record, channel, output, protocol["warmup_seconds"])
                metric = stats(record, channel, output, protocol["warmup_seconds"], masks[record.name], label_masks[record.name])
                key = (group, channel, method)
                dest = pooled.setdefault(key, {"count": 0, "squared_error": 0.0, "absolute_error": 0.0,
                                               "normal_count": 0, "anomaly_count": 0, "normal_rejected": 0, "anomaly_rejected": 0,
                                               "ambiguous_label_count": 0})
                for target, source in (("count", "scored_count"), ("squared_error", "forecast_squared_error_sum"),
                                       ("absolute_error", "forecast_absolute_error_sum"), ("normal_count", "normal_scored_count"),
                                       ("anomaly_count", "anomaly_scored_count"), ("normal_rejected", "normal_rejected_count"),
                                       ("anomaly_rejected", "anomaly_rejected_count"), ("ambiguous_label_count", "ambiguous_label_scored_count")):
                    dest[target] += metric[source]
        if record.name == "valve1/0.csv":
            cache[record.name] = (record, channel_outputs)
        if with_replay:
            export_replay(output_dir / "replay" / Path(record.name).with_suffix(".jsonl"), record, channel_outputs)
    aggregated = {}
    for (group, channel, method), values in pooled.items():
        aggregated.setdefault(group, {}).setdefault(channel, {})[method] = {
            **values, "forecast_rmse": math.sqrt(values["squared_error"] / values["count"]),
            "forecast_mae": values["absolute_error"] / values["count"],
            "normal_rejection_fraction": values["normal_rejected"] / values["normal_count"] if values["normal_count"] else None,
            "anomaly_rejection_fraction": values["anomaly_rejected"] / values["anomaly_count"] if values["anomaly_count"] else None}
    stress, stress_cache = {}, {}
    for index, channel in enumerate(protocol["channels"]):
        stress[channel], supplied, outputs = controlled_corruption(normal_test, channel, configurations[channel], protocol, index)
        stress_cache[channel] = (supplied, outputs)
    results = {"protocol": protocol, "environment": environment(protocol), "dataset": manifest(archive, recordings),
               "data_quality_audit": {
                   "distinct_pressure_values": int(len(np.unique(np.concatenate([r.values["Pressure"] for r in recordings])))),
                   "normal_samples_current_gt_50A_and_voltage_lt_50V": int(np.sum(
                       (normal.values["Current"] > 50) & (normal.values["Voltage"] < 50))),
                   "policy": "Original finite values are preserved. These descriptive checks do not establish the physical cause of an unusual reading."},
               "overlap_control": {"normal_tail_excluded": len(overlaps), "normal_rows_used": protocol["normal_test_stop"],
                                   "cross_file_duplicate_rows_excluded_from_pooled_scoring": duplicate_counts,
                                   "unique_measurements_with_conflicting_annotations": len(conflicts),
                                   "policy": "Reset each file; preserve all inputs. Pool each identical absolute timestamp + eight-sensor tuple once in lexicographic file order. Conflicting annotations are excluded from pooled label-stratified rejection counts, but retained for label-free forecast scoring. Per-file metrics retain original observations and annotations."},
               "calibration": calibration_details, "aggregate": aggregated, "per_file": per_file, "controlled_corruption": stress,
               "limitations": ["Not noise-free state accuracy or fault diagnosis.", "Database timestamps are not guaranteed acquisition timestamps.",
                               "Thirty-four experiments are not independent industrial deployments.", "Scalar random-walk KF can approach an EMA on regular data.",
                               "Normal-file model calibration need not generalize to faults.", "No cross-platform bitwise replay or hard-real-time guarantee."]}
    if with_benchmark:
        results["performance"] = benchmark(recordings, configurations, protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    if with_plots:
        plot_results(output_dir, normal_test, cache, stress_cache, results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Download the pinned public dataset if the archive is absent")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=HERE / "iiot_skab_protocol.json")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--export-replay", action="store_true", help="Write local per-observation audit JSONL; contains externally licensed measurements")
    args = parser.parse_args()
    if args.download:
        download_dataset(args.archive)
    protocol = json.loads(args.protocol.read_text())
    results = run(args.archive, args.output_dir, protocol,
                  with_benchmark=not args.skip_benchmark, with_plots=not args.skip_plots,
                  with_replay=args.export_replay)
    print(json.dumps({"archive_sha256": protocol["archive_sha256"], "output_dir": str(args.output_dir),
                      "normal_tail_excluded": results["overlap_control"]["normal_tail_excluded"],
                      "aggregate": results["aggregate"], "performance": results.get("performance")}, indent=2))


if __name__ == "__main__":
    main()
