#!/usr/bin/env python3
"""Reproducible end-to-end timing of the implemented linear Kalman subset.

Every timed implementation starts from an independent copy of the same state,
processes identical measurements, and returns all four FilterPy batch arrays.
Rust/Python conversion and result materialization are inside the timing region.
This intentionally distinguishes native batch acceleration from Python calls to
the compatibility facade for each predict/update step.

    python benchmarks/benchmark.py --steps 5000 --repeat 5 --output benchmarks/results.json

Use FILTERPY_UPSTREAM_PATH to benchmark a pinned source checkout; otherwise the
installed FilterPy is used. Build the Rust package in release mode first.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results.json"))
    parser.add_argument("--cases", default="scalar,position_1d,position_2d,position_3d")
    args = parser.parse_args()
    if args.steps < 1 or args.repeat < 1 or args.warmup < 0 or args.blas_threads < 1:
        parser.error("steps, repeat and blas-threads must be positive; warmup must be nonnegative")
    return args


def reference_checkout():
    explicit = os.environ.get("FILTERPY_UPSTREAM_PATH")
    if explicit:
        return Path(explicit).resolve()
    return None


def revision(path):
    if path is None:
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return None


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unavailable"


def package_version(name, module):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return getattr(module, "__version__", "source checkout")


def main():
    args = arguments()
    # Fix BLAS threading before importing NumPy/SciPy. Apply the same setting to
    # both implementations. This suite measures serial small-matrix filtering.
    thread_variables = ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                        "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]
    for variable in thread_variables:
        os.environ[variable] = str(args.blas_threads)
    checkout = reference_checkout()
    if checkout:
        sys.path.insert(0, str(checkout))

    import numpy as np
    import scipy
    import filterpy
    from filterpy.kalman import KalmanFilter as ReferenceKalmanFilter
    import filterpy_rust
    from filterpy_rust import KalmanFilter as RustKalmanFilter
    from filterpy_rust import batch_filter as rust_batch_filter

    def workload(axes, steps, seed=20261214):
        rng = np.random.default_rng(seed + axes)
        if axes == 0:
            n, m = 1, 1
            F, H = np.ones((1, 1)), np.ones((1, 1))
            Q = np.array([[0.01]])
        else:
            n, m = axes * 2, axes
            dt = 0.05
            F = np.kron(np.eye(axes), np.array([[1.0, dt], [0.0, 1.0]]))
            H = np.zeros((m, n))
            H[np.arange(m), 2 * np.arange(m)] = 1.0
            qblock = np.array([[dt**4 / 4.0, dt**3 / 2.0],
                               [dt**3 / 2.0, dt**2]]) * 0.05
            Q = np.kron(np.eye(axes), qblock)
        params = dict(x=np.zeros((n, 1)), P=np.eye(n) * 5.0,
                      F=F, Q=Q, H=H, R=np.eye(m) * 0.25)
        # Reproducible noisy trajectories; each axis has a different drift.
        t = np.arange(steps)[:, None] * 0.05
        velocities = np.linspace(0.4, 1.1, m)[None, :]
        observations = t * velocities + rng.normal(0.0, 0.5, size=(steps, m))
        return params, observations

    def configured(cls, params):
        kf = cls(dim_x=params["F"].shape[0], dim_z=params["H"].shape[0])
        for name, value in params.items():
            setattr(kf, name, value.copy())
        return kf

    def step_loop(cls, params, observations):
        kf = configured(cls, params)
        steps, n = len(observations), params["F"].shape[0]
        means = np.empty((steps, n, 1))
        covs = np.empty((steps, n, n))
        means_p, covs_p = np.empty_like(means), np.empty_like(covs)
        for i, z in enumerate(observations):
            kf.predict()
            means_p[i] = kf.x
            covs_p[i] = kf.P
            kf.update(z)
            means[i] = kf.x
            covs[i] = kf.P
        return means, covs, means_p, covs_p

    case_axes = {"scalar": 0, "position_1d": 1, "position_2d": 2, "position_3d": 3}
    selected = [name.strip() for name in args.cases.split(",") if name.strip()]
    unknown = set(selected) - set(case_axes)
    if unknown or not selected:
        raise SystemExit(f"Unsupported cases: {sorted(unknown)}; choose {', '.join(case_axes)}")

    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Fixed-matrix linear Kalman filter; all four batch output arrays materialized.",
        "methodology": {
            "steps_per_case": args.steps,
            "repeats": args.repeat,
            "warmups_per_method": args.warmup,
            "statistic": "median wall time in seconds",
            "timed_region": "construction/state copies, all updates, Python/Rust conversion, output arrays",
            "excluded": "input generation, imports, compilation, parity validation, file output",
            "method_order": "rotated between repetitions within each case",
            "blas_threads": args.blas_threads,
            "measurement_missingness": "none; dense measurements",
            "state_dtype": "float64",
            "limitations": [
                "Synthetic small-matrix CPU workloads, not whole robotics systems or GPU inference.",
                "This runner does not measure peak memory, power, or hard real-time deadlines.",
                "Stateful Rust facade rebuilds native state on each call; this cost is included.",
                "No comparison with existing Rust filters, Numba, C++, or a custom vectorized baseline.",
            ],
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_model": cpu_model(),
            "logical_cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "filterpy": getattr(filterpy, "__version__", "unknown"),
            "filterpy_installed_distribution_version": package_version("filterpy", filterpy),
            "filterpy_source": str(Path(filterpy.__file__).resolve()),
            "filterpy_source_revision": revision(checkout),
            "filterpy_rust": package_version("filterpy-rust", filterpy_rust),
            "filterpy_rust_source": str(Path(filterpy_rust.__file__).resolve()),
            "rust_source_revision": revision(Path(__file__).resolve().parents[1]),
            "rust_build": "Must be built with maturin build --release or maturin develop --release.",
            "thread_environment": {key: os.environ[key] for key in thread_variables},
        },
        "results": [],
    }

    print("Times include input conversion and all four output arrays; ratio >1 means Rust is faster.", flush=True)
    for name in selected:
        params, observations = workload(case_axes[name], args.steps)
        functions = {
            "filterpy_batch": lambda: configured(ReferenceKalmanFilter, params).batch_filter(observations[..., None]),
            "rust_batch": lambda: rust_batch_filter(observations, **params),
            "filterpy_step_loop": lambda: step_loop(ReferenceKalmanFilter, params, observations),
            "rust_step_loop": lambda: step_loop(RustKalmanFilter, params, observations),
        }
        expected = functions["filterpy_batch"]()
        parity = {}
        for method, fn in functions.items():
            result = fn()
            differences = []
            for got, want in zip(result, expected):
                if got.shape != want.shape:
                    raise AssertionError(f"{name}/{method}: shape {got.shape} != {want.shape}")
                np.testing.assert_allclose(got, want, rtol=2e-9, atol=2e-9,
                                           err_msg=f"{name}/{method}")
                differences.append(float(np.max(np.abs(got - want))))
            parity[method] = {"passed": True, "max_absolute_difference": max(differences)}
            for _ in range(args.warmup):
                fn()

        timings = {method: [] for method in functions}
        names = list(functions)
        for repeat in range(args.repeat):
            ordered = names[repeat % len(names):] + names[:repeat % len(names)]
            for method in ordered:
                start = time.perf_counter_ns()
                result = functions[method]()
                elapsed = (time.perf_counter_ns() - start) / 1e9
                # Keep materialized results alive until after the measured region.
                if result[0].shape[0] != args.steps:
                    raise AssertionError("incomplete result")
                timings[method].append(elapsed)

        statistics_by_method = {
            method: {
                "median_seconds": statistics.median(samples),
                "min_seconds": min(samples),
                "max_seconds": max(samples),
                "samples_seconds": samples,
                "updates_per_second": args.steps / statistics.median(samples),
            }
            for method, samples in timings.items()
        }
        medians = {name: row["median_seconds"] for name, row in statistics_by_method.items()}
        result_row = {
            "case": name,
            "steps": args.steps,
            "dim_x": params["F"].shape[0],
            "dim_z": params["H"].shape[0],
            "timings": statistics_by_method,
            "parity": parity,
            "rust_batch_speedup_vs_filterpy_batch": medians["filterpy_batch"] / medians["rust_batch"],
            "rust_step_speedup_vs_filterpy_step": medians["filterpy_step_loop"] / medians["rust_step_loop"],
        }
        report["results"].append(result_row)
        print(
            f"{name:14s} N={result_row['dim_x']} M={result_row['dim_z']} "
            f"FilterPy batch={medians['filterpy_batch']:.6f}s "
            f"Rust batch={medians['rust_batch']:.6f}s "
            f"batch ratio={result_row['rust_batch_speedup_vs_filterpy_batch']:.2f}x "
            f"step ratio={result_row['rust_step_speedup_vs_filterpy_step']:.2f}x",
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved raw timing samples and environment metadata to {args.output}", flush=True)


if __name__ == "__main__":
    main()
