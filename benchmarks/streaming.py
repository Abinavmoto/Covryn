"""Compare online state/covariance output with persistent and mutable APIs.

Run from an installed release wheel. FilterPy 1.4.5 is the numerical oracle.
OpenCV is an optional optimized C++ baseline, explicitly using float64.
No camera, detector, association, I/O or real-time guarantees are measured.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import time

# This standalone benchmark fixes CPU-library threading before importing either
# numerical runtime. Run in a fresh interpreter for these settings to apply.
for _thread_variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
from filterpy.kalman import KalmanFilter as ReferenceFilter
from filterpy_rust import KalmanFilter, StreamingKalmanFilter, Q_continuous_white_noise
from filterpy_rust import _core as native_core


def process_model(axes, dt):
    f = np.eye(axes * 2)
    f[np.arange(axes)*2, np.arange(axes)*2+1] = dt
    q = Q_continuous_white_noise(2, dt, 0.04, block_size=axes)
    return f, q


def workload(axes, steps, varying, seed):
    rng = np.random.default_rng(seed)
    dts = rng.uniform(0.04, 0.2, steps) if varying else np.full(steps, 0.1)
    models = [process_model(axes, float(dt)) for dt in dts]
    h = np.zeros((axes, axes*2))
    h[np.arange(axes), np.arange(axes)*2] = 1.0
    times = np.cumsum(dts)
    zs = [times[i] * np.arange(1, axes+1) + rng.normal(0, 0.5, axes)
          if i % 19 else None for i in range(steps)]
    return {
        "axes": axes, "models": models, "measurements": zs,
        "varying": varying, "x": np.zeros(axes*2), "P": np.eye(axes*2)*4,
        "H": h, "R": np.eye(axes)*0.25,
    }


def construct(engine, data, cv2=None):
    f, q = data["models"][0]
    n, m = len(data["x"]), len(data["R"])
    if engine in ("persistent", "persistent_into"):
        return StreamingKalmanFilter(x=data["x"], P=data["P"], F=f, Q=q,
                                     H=data["H"], R=data["R"])
    if engine == "opencv_f64":
        kf = cv2.KalmanFilter(n, m, 0, cv2.CV_64F)
        kf.statePost = data["x"].copy().reshape(-1, 1)
        kf.errorCovPost = data["P"].copy()
        kf.transitionMatrix, kf.processNoiseCov = f.copy(), q.copy()
        kf.measurementMatrix, kf.measurementNoiseCov = data["H"].copy(), data["R"].copy()
        return kf
    cls = ReferenceFilter if engine == "filterpy" else KalmanFilter
    kf = cls(dim_x=n, dim_z=m)
    kf.x, kf.P = data["x"].copy(), data["P"].copy()
    kf.F, kf.Q, kf.H, kf.R = f.copy(), q.copy(), data["H"].copy(), data["R"].copy()
    return kf


def replay(engine, data, cv2=None, instrument=False):
    # Construction and output-array allocation are measured separately from the
    # online loop. Every implementation writes the same x and P history.
    kf = construct(engine, data, cv2)
    size, n = len(data["measurements"]), len(data["x"])
    xs, ps = np.empty((size, n)), np.empty((size, n, n))
    step_ns = []
    start = time.perf_counter_ns()
    for i, z in enumerate(data["measurements"]):
        if instrument:
            tick = time.perf_counter_ns()
        if data["varying"]:
            f, q = data["models"][i]
            if engine in ("persistent", "persistent_into"):
                kf.set_process_model(f, q)
            elif engine == "opencv_f64":
                kf.transitionMatrix, kf.processNoiseCov = f, q
            else:
                kf.F, kf.Q = f, q
        kf.predict()
        if engine == "opencv_f64":
            if z is not None:
                kf.correct(z.reshape(-1, 1))
            xs[i], ps[i] = kf.statePost[:, 0], kf.errorCovPost
        elif engine == "persistent_into":
            kf.update_into(z, xs[i], ps[i])
        else:
            kf.update(z)
            xs[i], ps[i] = kf.x, kf.P
        if instrument:
            step_ns.append(time.perf_counter_ns() - tick)
    elapsed_ms = (time.perf_counter_ns() - start) / 1e6
    return xs, ps, elapsed_ms, step_ns


def version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def source_revision(root=None):
    root = Path(__file__).resolve().parents[1] if root is None else root.resolve()
    paths = [root / p for p in ("Cargo.toml", "Cargo.lock", "pyproject.toml",
                               "benchmarks/streaming.py", "examples/tracking_benchmark.rs")]
    paths += sorted((root / "src").glob("*.rs"))
    paths += sorted((root / "python/filterpy_rust").glob("*.py"))
    paths += sorted((root / "python/covryn").glob("*.py"))
    sources = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in paths}
    extension = Path(native_core.__file__).resolve()
    installed_modules = {}
    for module_name in ("filterpy_rust", "filterpy_rust.kalman", "filterpy_rust.common",
                        "filterpy_rust.streaming", "filterpy_rust.tracking",
                        "filterpy.kalman.kalman_filter"):
        module_path = Path(importlib.import_module(module_name).__file__).resolve()
        installed_modules[module_name] = {
            "path": str(module_path),
            "sha256": hashlib.sha256(module_path.read_bytes()).hexdigest(),
        }
    result = {"file_sha256": sources,
              "installed_python_modules": installed_modules,
              "installed_extension_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
              "installed_extension_bytes": extension.stat().st_size}
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True).strip())
        result.update(base_commit=head, working_tree_dirty=dirty)
    except (OSError, subprocess.CalledProcessError):
        result.update(base_commit=None, working_tree_dirty=None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--opencv", action="store_true", help="Require and include OpenCV CV_64F")
    parser.add_argument("--buffers", action="store_true", help="Also measure caller-owned streaming outputs")
    parser.add_argument("--source-root", type=Path,
                        help="Checkout corresponding to the installed implementation for provenance")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/streaming_results.json"))
    args = parser.parse_args()
    if args.steps < 2 or args.repeats < 3:
        parser.error("steps must be >= 2 and repeats >= 3")
    if version("filterpy") != "1.4.5":
        parser.error("This protocol requires the pinned independent reference filterpy==1.4.5")
    cv2 = None
    engines = ["filterpy", "mutable_facade", "persistent"]
    if args.buffers:
        engines.append("persistent_into")
    if args.opencv:
        import cv2
        cv2.setNumThreads(1)
        engines.append("opencv_f64")
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source": source_revision(args.source_root),
        "benchmark_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
            "numpy": version("numpy"), "scipy": version("scipy"),
            "filterpy": version("filterpy"), "filterpy_rust": version("filterpy-rust"),
            "opencv": None if cv2 is None else cv2.__version__,
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "thread_environment": {k: os.environ.get(k) for k in
                                   ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "protocol": {
            "steps": args.steps, "repeats": args.repeats, "warmups": 1, "seed": args.seed,
            "precision": "float64", "output_contract": "state and covariance after every step",
            "timed": "predict, update, required conversions, model setter if varying, and x/P history writes",
            "excluded": "initialization, history allocation, model generation, camera/detection/association/I/O",
            "gating": "disabled", "missing": "every nineteenth observation, including first",
            "caller_owned_outputs": args.buffers,
            "construction": "100 independent constructors, samples reported separately",
            "tail_pass": "one separately instrumented pass; raw ns include timer perturbation",
            "gc": "disabled only during timed repetitions",
            "comparison_notes": [
                "Mutable facade supports in-place NumPy edits; persistent interface uses owned state and explicit setters.",
                "OpenCV has different validation and covariance-update semantics; CV_64F state/covariance parity is checked on these workloads only.",
                "These are measurements of one stream, not a batch of independent tracked objects or end-to-end detection.",
                "persistent_into writes the same state/covariance histories through update_into; outputs remain independent of filter storage.",
            ],
        },
        "cases": [],
    }
    order_rng = np.random.default_rng(args.seed+1)
    for axes in (1, 2, 3):
        for varying in (False, True):
            data = workload(axes, args.steps, varying, args.seed+axes)
            reference_x, reference_p, _, _ = replay("filterpy", data)
            case = {"name": f"{axes}d_{'variable_dt' if varying else 'fixed_dt'}",
                    "state_dimension": axes*2, "measurement_dimension": axes, "engines": {}}
            for engine in engines:
                xs, ps, _, _ = replay(engine, data, cv2)  # warmup + correctness gate
                np.testing.assert_allclose(xs, reference_x, rtol=2e-9, atol=2e-10)
                np.testing.assert_allclose(ps, reference_p, rtol=2e-9, atol=2e-10)
                init_samples = []
                for _ in range(100):
                    tick = time.perf_counter_ns()
                    obj = construct(engine, data, cv2)
                    init_samples.append(time.perf_counter_ns()-tick)
                    del obj
                case["engines"][engine] = {
                    "elapsed_ms": [], "construction_ns": init_samples,
                    "max_state_absolute_error": float(np.max(np.abs(xs-reference_x))),
                    "max_covariance_absolute_error": float(np.max(np.abs(ps-reference_p))),
                }
            enabled = gc.isenabled()
            gc.disable()
            try:
                orders = []
                for _ in range(args.repeats):
                    order = order_rng.permutation(engines).tolist()
                    orders.append(order)
                    for engine in order:
                        _, _, duration, _ = replay(engine, data, cv2)
                        case["engines"][engine]["elapsed_ms"].append(duration)
            finally:
                if enabled:
                    gc.enable()
            case["execution_orders"] = orders
            for engine in engines:
                record = case["engines"][engine]
                _, _, _, step_ns = replay(engine, data, cv2, instrument=True)
                record["instrumented_step_ns"] = step_ns
                record["median_ms"] = float(np.median(record["elapsed_ms"]))
                record["min_ms"] = float(np.min(record["elapsed_ms"]))
                record["max_ms"] = float(np.max(record["elapsed_ms"]))
                record["construction_median_us"] = float(np.median(record["construction_ns"])/1000)
                record["instrumented_step_us"] = {
                    f"p{p}": float(np.percentile(step_ns, p)/1000) for p in (50, 95, 99)
                }
            baseline = case["engines"]["filterpy"]["median_ms"]
            for record in case["engines"].values():
                record["ratio_filterpy_over_engine"] = baseline / record["median_ms"]
            report["cases"].append(case)
            print(case["name"], {k: round(v["median_ms"], 3)
                                 for k, v in case["engines"].items()}, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
