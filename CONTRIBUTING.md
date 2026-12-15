# Contributing

Contributions should include a reproducible problem, a bounded change and
evidence for the resulting behavior. The project accepts numerical fixes,
documentation improvements, detector/sensor integration examples and measured
performance work.

For a concrete starting task, see [tracking contributor assignments](docs/CONTRIBUTOR_TRACKING_TASKS.md).
The guide defines shared detection metadata, connector acceptance criteria,
evaluation responsibilities and the first counting/dwell applications.

## Development setup

```bash
python -m venv .venv
# Activate the environment for your platform.
python -m pip install ".[test]"
python -m unittest discover -s tests -v
cargo test --locked --no-default-features
cargo test --locked --features tracking
cargo fmt --all --check
cargo clippy --locked --all-targets --features python,tracking -- -D warnings
```

Python wheels include the tracking feature. Rust callers opt in with
`features = ["tracking"]`; the numerical core has no default features.

## Numerical reports

Provide the package/commit, OS and architecture, Python/Rust and NumPy versions,
matrix shapes and values, measurement/time units, and a minimal input sequence.
Include expected and observed results, the independent reference if available,
and the tolerances used. Replace proprietary readings with a small equivalent
reproducer when possible.

Missing measurements, invalid measurements and rejected measurements are
different states. Preserve error atomicity and the owned-state contract when
changing the streaming API. Legacy NumPy in-place mutation remains supported by
the original facade.

## Performance reports

Use a release build. Record hardware, thread settings, warmup, every timing
sample, precision, input sizes and output requirements. Establish numerical
agreement before measuring. Include an optimized baseline when making claims
about implementation efficiency. Report initialization separately from steady
operation and include model changes when relevant.

Do not infer detector FPS, tracking quality or industrial accuracy from a
Kalman-kernel timing. The existing batch benchmark and streaming/association
benchmarks measure different contracts. Hardware-specific optimizations should
have an optional feature and a portable fallback where practical.

## Data and dependencies

Examples should run on generated data without downloading weights or footage.
Document dataset and model licenses separately from the MIT code license.
Keep video capture, detector runtimes, protocol clients and plotting libraries
outside the default core dependencies. Explain the benefit and footprint of a
proposed dependency.

## Pull requests

Describe the problem, implementation and user-visible behavior. Include the
checks that resolve the change's concrete risks. Keep public documentation
focused on library usage and guarantees. Contributions are distributed under
the project's MIT license; retain any required upstream notices.
