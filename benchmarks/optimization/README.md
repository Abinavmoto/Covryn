# Numerical core optimization measurements

These records predate the Covryn rename. Raw JSON, measured source hashes and
recorded paths retain their original values; current reproduction commands use
the Covryn name.

Python streaming measurements are recorded in
[`streaming_before.json`](streaming_before.json),
[`streaming_after.json`](streaming_after.json), and the
[comparison summary](streaming_comparison.json). See the
[integrated report](../../docs/PERFORMANCE_OPTIMIZATION.md) for their output
contract, environment, reference controls, variation and reproduction commands.
These Python timings are separate from the native fixtures below.

The `final_native` directory contains the final native measurements for the
small-matrix optimization. The baseline is commit
`37949a24a33bc919b6e777549808367a3ccd3d33`. The candidate is identified by its source
and executable SHA-256 hashes in [the manifest](final_native/manifest.json).

## Final results

Each measurement replays 20,000 pre-created observations. Times below are medians
of nine samples, in milliseconds for the complete replay. Both programs used the
same benchmark source, Rust 1.87.0, the release profile with thin LTO and one codegen
unit, and CPU affinity `[0]` on the recorded Intel Xeon Platinum 8573C host.

| State / measurement dimensions | Ordinary update: baseline → candidate | Ratio | Owned gated update: baseline → candidate | Ratio |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 17.003 → 3.538 ms | 4.805× | 16.597 → 1.750 ms | 9.486× |
| 2 / 1 | 20.130 → 4.121 ms | 4.884× | 18.478 → 4.472 ms | 4.132× |
| 4 / 2 | 23.711 → 8.998 ms | 2.635× | 29.015 → 9.556 ms | 3.036× |
| 6 / 3 | 56.240 → 23.313 ms | 2.412× | 57.976 → 32.722 ms | 1.772× |
| 6 / 4 | 53.805 → 32.128 ms | 1.675× | 54.778 → 28.213 ms | 1.942× |
| 9 / 3, dynamic fallback | 523.400 → 575.266 ms | 0.910× | 538.263 → 635.784 ms | 0.847× |

The ratio is baseline time divided by candidate time; values below one indicate
a slower candidate. The final dynamic fallback case was approximately 9.9%
slower for ordinary updates and 18.1% slower for gated updates. General-dimension
acceleration is not established by these results. Earlier balanced, pinned runs
were near parity and also showed substantial variation; all observations are
retained below. The targeted small-dimension results should not be extrapolated
to arbitrary matrix sizes.

This is a shared host. Local compilation and other agents' timing runs were
paused during measurement, but CPU frequency and other host activity were not
controlled. The raw sample distributions are part of the result, including the
unusual relative ordering of some ordinary and gated measurements. End-to-end
application latency additionally includes ingestion, model inference, Python
calls and other work outside this native fixture.

The final states and covariances were checked against the baseline with an
absolute-plus-relative tolerance of `2e-11 * (1 + max(abs(a), abs(b)))`. Actual
maximum differences are recorded per case in
[the machine-readable comparison](final_native/comparison.json). Each timed
repetition also reproduced its own untimed reference state exactly.

## Allocation measurements

Allocation counts come from a separate executable, so its allocator hooks do
not affect the latency measurements. They count successful allocation calls and
requested bytes, excluding construction, input generation and the filter clone.
They do not measure resident or peak memory.

For the five specialized dimension pairs, the ordinary
`predict(None, None, 1.0)` / `update(...)` replay makes **zero steady-state heap
allocations**, compared with 549,180–628,098 baseline allocations per 20,000 steps.
The owned `update_gated` result retains two allocations per observed input for
the independent residual and covariance arrays: 38,918 allocations in this
fixture, compared with 586,610–665,342 before optimization. Missing observations
do not create those arrays.

Arbitrarily sized controls retain the dynamic `B * u` product, and arbitrary
matrix dimensions retain dynamic working allocations. The `(9, 3)` fixture
decreased allocation calls from 628,098 to 509,180 for ordinary updates and from
665,342 to 507,971 for gated updates. Fewer allocations did not establish a
latency improvement for this case.

The additive scalar-summary methods avoid constructing owned innovation outputs
on the specialized paths. The common before/after benchmark uses existing
`update` and `update_gated` methods, so these counts do not rely on substituting a
different public API in the candidate.

## Fixture and reproduction

The fixture is in [`examples/core_benchmark.rs`](../../examples/core_benchmark.rs),
and allocation instrumentation is in
[`examples/core_allocations.rs`](../../examples/core_allocations.rs). All
observations are deterministic: a trigonometric signal, a missing observation
every 37 steps, and a `+20` spike every 211 steps. The gated mode uses a squared
Mahalanobis threshold of 16. Inputs, model matrices and operation order are
identical between revisions. No random generator is used.

Each case performs two untimed full replays, then nine measured replays from
fresh filter clones. The order of the twelve case/mode combinations rotates
between repetitions. Prediction, correction, required diagnostics and result
destruction are timed. Construction, input generation, filter cloning and output
comparisons are outside the measured section.

Create a detached baseline worktree and copy the same fixture files into it:

```sh
git worktree add --detach ../covryn-baseline-native 37949a24a33bc919b6e777549808367a3ccd3d33
cp examples/core_benchmark.rs examples/core_allocations.rs ../covryn-baseline-native/examples/
cargo +1.87.0 build --locked --release --example core_benchmark --example core_allocations
cargo +1.87.0 build --locked --release --manifest-path ../covryn-baseline-native/Cargo.toml --example core_benchmark --example core_allocations
```

On Linux, choose one CPU allowed by the environment and use that same affinity
for both variants. The recorded final run used CPU 0:

```sh
taskset -c 0 ../covryn-baseline-native/target/release/examples/core_benchmark 20000 9 > timing_before.json
taskset -c 0 target/release/examples/core_benchmark 20000 9 > timing_after.json
taskset -c 0 ../covryn-baseline-native/target/release/examples/core_allocations 20000 > allocations_before.json
taskset -c 0 target/release/examples/core_allocations 20000 > allocations_after.json
```

The timing executable optionally accepts a case name as its third argument,
for example `10000 3 dynamic_fallback`. Keep build flags, affinity, fixture
source, steps and repetitions identical for a comparison. The exact compiler,
source hashes, executable hashes, protocol and dates used here are retained in
the manifest. The library adds no dependencies, unsafe code, target CPU flags or
fast-math settings for this optimization; the allocation-count example alone
wraps the system allocator for measurement.

## Retained investigation records

- [`final_native/`](final_native/) is the final matched-source timing and
  allocation capture, including all raw samples and final state/covariance
  arrays.
- [`initial_native/`](initial_native/) preserves the initial all-case capture
  and its exact benchmark source before the optional case selector was added.
  The initial candidate had no explicit general-helper inlining boundary.
- [`fallback_paired/`](fallback_paired/) preserves the first fixed-CPU,
  alternating-order fallback comparison. The aggregate baseline/candidate
  ratios were 0.967× ordinary and 0.903× gated, with considerable drift.
- [`isolation_experiment/`](isolation_experiment/) compares baseline, original
  candidate and a candidate with `#[inline(never)]` on the two general-dimension
  helpers. All twelve process runs and process CPU counters are retained.
  Separating the dynamic correction produced an approximately 16 KB compiled
  helper instead of placing it in the approximately 56 KB combined dispatcher
  on this compiler. The isolated candidate's baseline-relative timing ratios
  of 1.014× and 1.018× are inconclusive. The explicit separation was retained to
  bound the compiled dispatcher's code, with no arithmetic changes.

The investigation records are preserved to show the variability and the
general-dimension limitation. The final table uses only `final_native` samples.
