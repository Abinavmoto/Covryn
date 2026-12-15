# SKAB industrial sensor evaluation

This evaluation replays real pressure, motor-temperature and flow recordings through
causal estimators. The recorded FliterRs baseline matches the equivalent FilterPy
equations and reduces measured replay time on the recorded host. Estimation
quality remains dependent on
the model: a tuned EMA is competitive, and a fixed innovation gate can reject
genuine changes in the recorded signal for minutes.

Recorded on 14 December 2026. Full configuration, per-file metrics, source hashes
and timing samples are in [the machine-readable results](../benchmarks/iiot_skab_results.json).
This report retains the name used for that measured build; the project is now
Covryn. The rename does not change the recorded results.
The [protocol](../benchmarks/iiot_skab_protocol.json),
[loader](../benchmarks/iiot_skab_data.py) and
[runner](../benchmarks/iiot_skab.py) are versioned alongside this report.

## Data and scope

The [Skoltech Anomaly Benchmark](https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab)
contains measurements from a water-circulation testbed. This study uses Kaggle
dataset version 1, corresponding to the author's SKAB v0.9 corpus, by Iurii D.
Katser and Vyacheslav O. Kozitsin (2020), DOI
[10.34740/KAGGLE/DSV/1693952](https://doi.org/10.34740/KAGGLE/DSV/1693952).

| Archive property | Observed value |
| --- | --- |
| Compressed archive | 1,300,142 bytes |
| CSV recordings | 35: one normal file and 34 labeled experiments |
| Rows before overlap exclusions | 46,860 |
| Available sensor channels | 8 |
| Evaluated channels | Pressure, motor temperature, flow |
| Recorded intervals above one second | 2,473 |
| Largest recorded interval | 242 seconds |
| Blank or nonfinite sensor cells | None in this pinned archive |

The source timestamps describe writes to a database, without a specified timezone.
They are not guaranteed sensor-acquisition times. Elapsed intervals are preserved;
a long interval is not proof of packet loss. State resets at each recording.

The dataset contains condition annotations, not noise-free physical states. The
main quality metric is **pre-update prediction error against the next recorded
observation**. Its horizon follows the recorded interval. It is neither a fixed
one-second forecast nor a measurement of physical-state denoising accuracy.

Pressure has only ten distinct values across the archive. Seven normal-file
samples simultaneously have current above 50 A and voltage below 50 V. Those
checks flag unusual source values without establishing their cause. Values are
preserved; current and voltage are outside this first three-channel study.

## Overlap and annotation controls

The normal file's final 571 rows are identical in timestamp and all eight sensor
values to the beginning of `other/14.csv`. They are excluded before calibration.
The retained normal prefix is split by zero-based half-open index:

| Segment | Indices | Rows | Purpose |
| --- | --- | ---: | --- |
| Fit | `[0:5298]` | 5,298 | Estimate a measurement-variance proxy |
| Validation | `[5298:7064]` | 1,766 | Select declared filter/EMA parameters |
| Normal holdout | `[7064:8830]` | 1,766 | Evaluate without tuning |
| Excluded tail | `[8830:9401]` | 571 | Prevent overlap with an experiment |

All 34 experiment files remain outside parameter selection. Another 443 rows
overlap between experiment files. Pooled scoring counts identical absolute
timestamp/eight-sensor tuples once, in lexicographic file order; each replay still
receives its entire original recording. Per-file results retain all observations.

There are **253 distinct duplicated measurements with conflicting annotations**.
They remain in label-free forecast scoring, but are excluded from pooled
normal/anomaly rejection summaries. Per-file annotations remain unchanged.
Rejection fractions are descriptive; they are not fault-detection precision or recall.

This is a declared engineering evaluation, not a reproduction of the SKAB
leaderboard protocol or evidence from 34 independent industrial deployments.

## Models and parameter selection

Each channel has an independent scalar random-walk model: `F=H=1`, `Q=q*dt`.
The initial mean is the first finite observation and `P=R`. That observation is
consumed once; its forecast is unavailable. Missing prefixes remain unavailable.
The first 60 recorded seconds of each replay are excluded from aggregate errors.

`R` is estimated from robust first differences on the fit segment. The runner
records its fallback for zero MAD and its numerical floor. This is a model
parameter containing both measurement variation and process dynamics, not a
calibrated sensor uncertainty. Six declared `q/R` candidates are evaluated on
normal validation data. EMA time constants use the equivalent nominal steady
gains as a comparable six-candidate grid and are selected independently.

The EMA uses `1-exp(-elapsed/tau)` with elapsed time since its last observation.
The Kalman variants use actual recorded `dt`; the gated version rejects NIS
above 9 using the same model as the ordinary version. Missing observations skip
correction. Labels, future measurements and recorded references cannot enter the
replay API. For regular data, a scalar random-walk KF can approach an EMA.

## Recorded-observation prediction

Lower RMSE is better for this objective. Persistence predicts the next reading
from the last available reading; it does not use the target observation early.

### Held-out normal segment

Each channel has 1,708 scored observations after initialization exclusion.

| Channel | Unit | Persistence | EMA | Kalman | Gated Kalman |
| --- | --- | ---: | ---: | ---: | ---: |
| Pressure | bar | 0.3293 | 0.2494 | 0.2488 | 0.2489 |
| Motor temperature | °C | 0.2423 | 0.1933 | 0.1935 | 0.2355 |
| Flow | L/min | 0.5493 | 0.4655 | 0.4648 | 0.4669 |

### Experiment recordings

Each channel has 35,150 scored observations after warmup and duplicate handling.

| Channel | Unit | Persistence | EMA | Kalman | Gated Kalman |
| --- | --- | ---: | ---: | ---: | ---: |
| Pressure | bar | 0.3524 | 0.2617 | 0.2599 | 0.2599 |
| Motor temperature | °C | 0.1768 | 0.1456 | 0.1454 | 0.2562 |
| Flow | L/min | 2.4585 | 2.9839 | 2.9850 | 11.7520 |

Ordinary Kalman filtering and EMA are close on these recordings. The ordinary
filter improves prediction relative to persistence for pressure and temperature.
For flow, persistence has lower RMSE during experiments: both smoothers lag
abrupt changes, and fixed gating makes this substantially worse. These outcomes
must remain alongside the favorable runtime results.

The fixed, predeclared plot example is `valve1/0.csv`. Its gated temperature
filter rejects 234 consecutive observations, reaching an accepted-observation age
of **245 seconds**. This is visible staleness in the estimator, not measured
compute or network latency. Gating remains disabled by default in the library.

Per-file results also describe crossing 90% of a recorded median shift following
the first supplied anomaly onset. The target uses fixed evaluation-only windows;
three consecutive recorded samples are required, with a 120-second horizon.
The metric is not settling time, physical ground truth or an anomaly score.
Cases with insufficient data or small shifts are explicitly ineligible.

## Controlled corruption of a real recording

The separate stress experiment adds seeded Gaussian noise, two signed spikes,
random missing observations and a 20-second missing block to the held-out normal
segment. Settings stay frozen from uncorrupted normal validation. The original
recording is available only to the scorer; it is a measured reference, not a
noise-free physical trajectory.

RMSE against that original recording:

| Channel | Unit | Corrupted input with hold | EMA | Kalman | Gated Kalman |
| --- | --- | ---: | ---: | ---: | ---: |
| Pressure | bar | 0.3548 | 0.2486 | 0.2489 | 0.2493 |
| Motor temperature | °C | 0.1298 | 0.1572 | 0.1573 | 0.2262 |
| Flow | L/min | 0.3749 | 0.3696 | 0.3691 | 0.4109 |

Filtering helps pressure recovery under this chosen corruption. Temperature
reconstruction is worse overall after smoothing, even though individual injected
spikes are attenuated. Flow has a smaller benefit for ordinary filtering and a
loss with this gate. The JSON separates missing-interval and spike errors.
This experiment does not establish recovery from every real sensor fault.

## Runtime and model reuse

The benchmark runs the same ordinary scalar KF equations on three fixed recordings:
`other/11.csv`, `valve1/0.csv`, and `valve2/0.csv`. Each channel processes **2,938
observations**, with independent initialization per file. Both Rust variants are
checked against FilterPy's full forecast, estimate and covariance histories before
timing, with `rtol=1e-9`, `atol=1e-10`. Maximum absolute discrepancy across those
outputs is approximately **1.42e-14**.

Median whole-loop time from seven repetitions, with randomized implementation
order and raw samples retained:

| Channel | FilterPy 1.4.5 | FliterRs, reused model | FliterRs, set every step | FilterPy / reused |
| --- | ---: | ---: | ---: | ---: |
| Pressure | 115.56 ms | 25.65 ms | 40.76 ms | 4.51x |
| Motor temperature | 97.58 ms | 26.51 ms | 28.14 ms | 3.68x |
| Flow | 94.85 ms | 21.51 ms | 26.35 ms | 4.41x |

The reused-model variant calls the setter only when elapsed time changes. It
makes **321** process-model updates instead of **2,935**, an 89.1% reduction, with
equivalent outputs. This is an adapter optimization, not a new matrix backend.

Timing includes constructors, array allocation, timestamps, input conversion,
model setters and required forecast/state/covariance/status access. File parsing,
calibration, JSONL writing and plotting are excluded. Rust's public update also
returns NIS; no manual NIS computation is added to the FilterPy reference.

Environment: INTEL(R) XEON(R) PLATINUM 8573C; Linux-6.18.64-x86_64-with-glibc2.41;
Python 3.12.16, NumPy 2.5.5,
SciPy 1.18.1, FilterPy 1.4.5, FliterRs 0.1.0 installed release
wheel. BLAS/OpenMP thread environment variables were set to one. This is a shared
host; the raw samples show substantial variation. These ratios do not establish
native-only latency, p99, deployed footprint or sensor-to-decision latency.
Repeat on intended hardware before making an edge-device claim.

The results identify the measured runner/loader by source hashes, the evaluated
configuration by canonical JSON hash, and the installed extension/wrapper by
file hashes. The recorded base commit precedes these evaluation additions;
source hashes identify the measured working files, which were published in
[commit 0499480](https://github.com/Abinavmoto/Covryn/commit/04994804e5831ef10d6eab7afd7247029da84d49).
A subsequent loader change rejects malformed ZIP paths that Python normalizes on
Windows. Replaying the verified archive after that change produced identical
quality results; the original timing samples are retained. See the
[portability check](../verification/iiot_skab_portability_checks.json).

## Reproduce

From a checkout with Covryn installed:

```sh
python -m pip install '.[test]' matplotlib
python benchmarks/iiot_skab.py --download --archive data/skab-v1.zip --output-dir benchmark-output/skab
```

For the recorded thread configuration on a POSIX shell:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/iiot_skab.py --archive data/skab-v1.zip --output-dir benchmark-output/skab
```

`--skip-plots` removes the matplotlib requirement. `--skip-benchmark` skips the
FilterPy timing comparison. `--export-replay` writes per-observation JSONL with
measurements, units, pre-update forecasts, estimates, model variances, update
status, NIS and accepted-observation age. Those local files contain external data
and are not committed. No labels are supplied to the estimator.

The pinned archive SHA-256 is
`f25251d08c21ecdb6654e2df6c54053baaea2c8263de45bfd05c4852eca89592`.
The downloader rejects a changed hash and preserves a conflicting local file.
It streams a bounded download and the parser reads ZIP members without extracting
them. The versioned JSON includes archive/member hashes and recording metadata.

## Verification and limits

The suite includes 19 new offline parser/replay checks: archive validation,
timestamp order, missingness, causal forecasts, single-use initialization,
per-record reset, numerical parity, duplicate/ambiguous-label handling and cached
model equivalence. The complete **88-test Python suite passes locally against
both FilterPy 1.4.5 and 2.0.0** with the same installed FliterRs wheel. CI repeats
the two reference checks without rebuilding a second wheel or replacing the
1.4.5 benchmark environment. See the [verification record](../verification/iiot_skab_checks.json).

There are no new production dependencies or native API changes. This study does
not establish general anomaly detection, remaining useful life, safe control,
hard real-time behavior, cross-platform bitwise identity or real-camera tracking
quality. Future improvements should address an observed consumer requirement or
failure mode, rather than imply that an implementation language fixes modeling.

## Dataset attribution and license

The Kaggle page declares AGPL-3.0; the upstream repository identifies GPL-3.0.
Dataset archives, local audit records and data-derived figures retain their
external provenance and are not represented as MIT software. The project does
not bundle upstream SKAB algorithms or raw dataset files. See
[third-party notices](../THIRD_PARTY_NOTICES.md).
