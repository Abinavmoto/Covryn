# Numerical core and streaming boundary

This change targets repeated small-state estimation while retaining the existing
Rust and Python interfaces. The measurements below compare a release build with
the previous implementation at `37949a24a33bc919b6e777549808367a3ccd3d33`.
They measure filtering components on one shared host, not detector inference,
camera latency or hard real-time behavior.

The raw records predate the Covryn rename and retain their measured source
paths, package names and hashes. The rename changes documentation and import
aliases; it does not replace these measurements with results from a later build.
The Python timings also predate the additional byte-range and alignment checks
for caller-owned NumPy buffers. Those checks are covered by the final Covryn
regression suite; the recorded boundary timings describe the captured earlier
wheel. The numerical kernel source is unchanged by the rename and boundary fix.

## Recorded native results

Measured on Linux x86-64 with an Intel Xeon Platinum 8573C and Rust 1.87,
pinned to CPU 0. Each time below is the median full-loop duration divided by
20,000 events. A ratio above one means the candidate took less time.

| State / measurement | Ordinary before (µs/event) | Ordinary after (µs/event) | Before / after | Owned gated before / after |
| --- | ---: | ---: | ---: | ---: |
| 1 / 1 | 0.850 | 0.177 | 4.81× | 9.49× |
| 2 / 1 | 1.006 | 0.206 | 4.88× | 4.13× |
| 4 / 2 | 1.186 | 0.450 | 2.64× | 3.04× |
| 6 / 3 | 2.812 | 1.166 | 2.41× | 1.77× |
| 6 / 4 | 2.690 | 1.606 | 1.67× | 1.94× |
| 9 / 3 | 26.170 | 28.763 | 0.91× | 0.85× |

**The generic `(9,3)` case was slower in this recorded final run:** about 10%
more time for ordinary correction and 18% more for the full gated contract.
Pinned, alternating follow-up measurements had broad variation and did not
establish a general-dimension speedup. This change makes a measured claim for
the listed specialized cases, not every valid filter size. The exploratory and
follow-up results are retained alongside the final measurement.

Final state/covariance differences between the before/after implementations
were at most `1.39e-16` on these fixtures. For each specialized ordinary loop,
measured allocation calls fell from 549,180–628,098 to zero over 20,000 events.
The full owned gated result still made 38,918 calls, corresponding to two owned
arrays for each present observation. The general path also allocated less,
despite its slower recorded timing. These counts exclude construction and input
creation as described below.

The timing executable grew from 611,584 to 665,696 bytes (54,112 bytes, 8.8%).
This is the compiled benchmark executable, not a deployment RAM measurement.

[Final native comparison](../benchmarks/optimization/final_native/comparison.json) ·
[Final source/build manifest](../benchmarks/optimization/final_native/manifest.json) ·
[All raw runs and follow-ups](../benchmarks/optimization/README.md)

## Recorded Python streaming results

These are median times for the same 5,000-event state/covariance output contract.
The three candidate modes and reference engines run in the same seeded benchmark
process. The baseline uses the previous installed implementation in a separate
process on the same CPU affinity and dependency environment.

| Workload | Previous API before | Same API after | Output buffers after | OpenCV CV_64F after | FilterPy after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1D fixed interval | 27.63 ms | 21.24 ms | 17.70 ms | 44.97 ms | 175.45 ms |
| 1D variable interval | 48.44 ms | 27.89 ms | 24.64 ms | 42.52 ms | 128.37 ms |
| 2D fixed interval | 31.98 ms | 22.20 ms | 19.42 ms | 46.60 ms | 160.89 ms |
| 2D variable interval | 49.56 ms | 34.79 ms | 32.69 ms | 62.99 ms | 173.64 ms |
| 3D fixed interval | 32.84 ms | 23.30 ms | 20.45 ms | 48.01 ms | 149.92 ms |
| 3D variable interval | 53.56 ms | 46.30 ms | 42.65 ms | 53.28 ms | 162.18 ms |

The unchanged persistent API took 1.16–1.74× less median time than the earlier
implementation across these captures. Caller-owned buffers took a further
1.06–1.20× less time than copied properties within the candidate run. In the
3D variable-interval fixture, buffer output took 42.65 ms versus 53.28 ms for
OpenCV CV_64F. This result applies to this workload and environment; it does not
establish universal superiority over OpenCV or end-to-end detection gains.

Unchanged FilterPy/OpenCV controls also varied between the baseline and candidate
processes. The before/after ratios therefore describe observed shared-host
medians, not a precise isolated causal estimate. Raw ranges, instrumented tails,
constructor samples and engine orders remain available for every case. The
mutable compatibility facade is included in the raw results as well.

Across the candidate engines, maximum absolute differences from FilterPy were
`6.83e-13` for state and `1.12e-15` for covariance. The compiled Python extension
grew from 964,584 to 1,074,344 bytes (109,760 bytes, 11.4%) across the integrated
core/tracking change. No runtime dependency was added. Reduced allocation counts
are not a measured reduction in resident memory; deployment RSS remains unmeasured.

[Python comparison and environment](../benchmarks/optimization/streaming_comparison.json) ·
[Raw baseline](../benchmarks/optimization/streaming_before.json) ·
[Raw candidate](../benchmarks/optimization/streaming_after.json)

## Implementation

Prediction uses stack-backed temporary matrices for state sizes 1, 2, 4 and 6.
Correction specializes `(state, measurement)` sizes `(1,1)`, `(2,1)`, `(4,2)`,
`(6,3)` and `(6,4)`. Other dimensions use the dynamic implementation. Public
state remains owned `DMatrix`/`DVector` storage. Prior/posterior destinations are
reused, and the general helpers are compiled separately to limit growth of the
small-state dispatcher.

All paths retain Cholesky innovation solves, Joseph covariance updates,
symmetrization, finite-value checks and transactional failures. Native
`update_gated_summary` returns `(status, optional NIS)` without constructing an
owned residual/covariance output on the specialized paths. `innovation_summary`
returns nonmutating `(NIS, log_likelihood)` diagnostics. Existing methods and
their owned return values remain available.

The Python streaming object reuses owned measurement storage. Its usual
`update` method uses the lightweight native result. The optional `update_into`
method writes state and covariance into caller-owned NumPy buffers; it removes
two property calls and their newly allocated arrays. `copy_state_into` copies
state without a correction. Both validate buffers before mutation and preserve
filter state and output contents on error. They never expose native memory.
See [Streaming](STREAMING.md#reuse-output-storage) for the complete contract.

## Native measurement protocol

The same [timing executable](../examples/core_benchmark.rs) is built in both
worktrees with release optimization, the same Rust toolchain, lockfile and
profile. Each fixture has 20,000 pre-created observations and nine timed
repetitions after warmup. Cases cover all five specialized dimension pairs and
a `(9,3)` dynamic fallback, with ordinary and gated corrections. The gated case
retains the existing owned innovation output contract. Missing observations and
outlying observations are deterministic.

Construction, input generation and initial cloning are excluded. Prediction,
correction, required diagnostics and returned-object destruction are included.
Every repetition starts from the same state. Case order rotates between
repetitions. Final state/covariance comparisons and complete timing samples are
retained with source, compiler and executable hashes.

The separate [allocation executable](../examples/core_allocations.rs) counts
allocator calls and requested bytes around the same loops. Allocation
instrumentation is absent from the timing executable. Counts exclude input
creation and construction; they are not RSS, retained memory or peak memory.
The allocator wrapper is confined to the benchmark executable. Production code
adds no unsafe block or dependency for this measurement.

The specialized ordinary loops perform zero measured steady-state heap
allocations with pre-created observations and no controls. Full owned
`update_gated` outcomes still allocate their residual and covariance. Control
products, construction, model replacement, snapshots, batch histories, general
dimensions, tracking and the Python runtime can allocate. The library does not
claim general allocation-free operation.

## Python streaming measurement protocol

The [streaming benchmark](../benchmarks/streaming.py) processes 5,000 observations
per case, with one warmup and seven repetitions. Every engine saves state and
covariance after each event. It covers 1D, 2D and 3D position/velocity models,
fixed and changing intervals, and a missing observation every nineteenth event.
BLAS thread counts are fixed to one. Engine order is seeded and randomized.

The baseline and candidate run in fresh processes with their respective installed
packages. Source manifests identify the corresponding worktree, installed
Python files, extension hash, interpreter, dependencies and CPU affinity.
Constructor costs are reported separately. Timed loops include prediction,
correction, input conversion, model setters when needed, and output history
writes. History allocation and model generation are outside the loop.

FilterPy 1.4.5 is the independent numerical reference. Optional OpenCV uses
`CV_64F` and one configured thread. Its validation and covariance-update
semantics differ, so numerical agreement is checked for the measured fixtures;
timing does not imply interchangeable contracts. The optional `--buffers` case
uses `update_into` with the same output histories.

```bash
python benchmarks/streaming.py --opencv --buffers \
  --output benchmark-output/streaming-optimized.json
cargo run --locked --release --example core_benchmark -- 20000 9
cargo run --locked --release --example core_allocations -- 20000
```

Run comparisons without other local builds or benchmarks. Keep raw samples and
source/build identities. Shared-host timings can vary substantially, and
per-event instrumented tails include timer perturbation. Additional runs for a
specific regression are retained separately rather than replacing unfavorable
samples. Target-hardware results and application measurements remain necessary.
