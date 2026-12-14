# Measured performance — FliterRs 0.1.0

Measured 14 December 2026. These are actual local timings, not projected speedups.

## Results

Each case processes **5,000 sequential measurements** and materializes all four output arrays. Values below are the median of five timed repetitions after one warmup. Dimensions are state / observation count.

| Case | Dimensions | FilterPy batch | Rust batch | Batch speedup | Python per-step median ratio |
| --- | --- | --- | --- | --- | --- |
| scalar | 1 / 1 | 248.83 ms | 10.24 ms | 24.30x | 1.28x |
| position_1d | 2 / 1 | 246.03 ms | 16.09 ms | 15.29x | 1.33x |
| position_2d | 4 / 2 | 242.28 ms | 24.70 ms | 9.81x | 1.16x |
| position_3d | 6 / 3 | 251.31 ms | 50.15 ms | 5.01x | 1.10x |

The batch medians show a **5.0x–24.3x improvement** for these workloads. Individual calls through the mutable Python facade show only about 1.1x–1.3x median ratios; their timing ranges overlap, so do not treat that as an established per-call advantage.

## Timing variability and numerical agreement

This was a shared hosted machine, without exclusive CPU allocation or frequency pinning. Variation is substantial. Preserve the raw samples, reproduce on the intended machine, and avoid presenting these median ratios as universal constants.

| Case | FilterPy batch observed range | Rust batch observed range | Maximum absolute difference in Rust batch outputs |
| --- | --- | --- | --- |
| scalar | 170.99–731.21 ms | 8.13–42.27 ms | 1.42e-14 |
| position_1d | 174.31–270.61 ms | 9.80–40.44 ms | 2.84e-14 |
| position_2d | 222.08–248.86 ms | 15.28–25.72 ms | 5.68e-14 |
| position_3d | 230.32–384.21 ms | 26.51–71.33 ms | 5.68e-14 |

All four arrays were compared before timing with relative/absolute tolerance 2e-9. Maximum absolute differences in these particular cases were below 6e-14. That is an observation about these inputs, not an error bound for all models.

## Method

- Reference: installed FilterPy 1.4.5, not its development checkout.
- Rust: release profile, thin LTO, one codegen unit, Rust 1.100.1.
- Same float64 model/state/data, same filtering equations and returned arrays.
- Includes model construction, input copies, Python/Rust boundary and output materialization.
- Excludes compilation, imports, data generation, correctness checks and file output.
- One BLAS thread for the reference; each implementation processes one sequence serially.
- Method order rotates between repetitions; all samples are retained.
- Reference column measurements are reshaped inside its timed call; Rust accepts dense (T,M) input.
- Rust uses a Cholesky solve and native bookkeeping; FilterPy uses its existing explicit inverse implementation. The result measures this implementation as a whole, not the Rust language in isolation.

## Environment

- CPU: INTEL(R) XEON(R) PLATINUM 8573C
- OS: Linux-6.18.64-x86_64-with-glibc2.41
- Python: 3.12.16
- NumPy: 2.3.5; SciPy: 1.17.0

## Reproduce

```bash
python -m pip install ".[test]"
python benchmarks/benchmark.py --steps 5000 --repeat 5 --output benchmarks/results.json
```

Raw samples and source paths: [benchmarks/results.json](benchmarks/results.json). Benchmark code: [benchmarks/benchmark.py](benchmarks/benchmark.py).

## Scope limits

These measurements cover synthetic small dense linear models on one x86_64 Linux environment. They do not measure full robot performance, detector inference, memory reduction, energy use, ARM/MCU execution or real-time deadlines. There is no benchmark against Numba, a custom vectorized baseline, C++, smelly, minikalman or other Rust filters. No extrapolation to large matrices is justified.
