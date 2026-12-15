# Installation

Covryn provides the Python imports `covryn` and `filterpy_rust` from the
same `filterpy-rust` distribution. Both expose the same classes and functions.
The Rust package remains `filterpy-rust-core` (library `filterpy_rust_core`), and
applications may use `covryn` as their Cargo dependency alias. These retained
package names preserve existing integrations; see [Naming](NAMING.md).
Version 0.1.0 is available as source and GitHub Actions wheel artifacts.

## Python wheels

Prebuilt wheels require **64-bit CPython 3.12**. A Rust compiler is not needed to install a wheel.

| GitHub Actions artifact | Platform |
| --- | --- |
| `wheel-cp312-Linux-X64` | Linux x86-64 with glibc 2.28 or newer |
| `wheel-cp312-Windows-X64` | Windows x86-64 |
| `wheel-cp312-macOS-ARM64` | macOS on Apple Silicon |

Linux wheels target glibc rather than musl/Alpine. The macOS wheel is for ARM64; Intel Macs require a source build. The wheel filename records the exact interpreter, ABI and platform tags.

1. Sign in to GitHub and open the [verify workflow](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml).
2. Select a successful run for the branch and commit you want to install. Development features are available only from that branch's artifacts until merged.
3. Download the matching artifact from the run summary and extract its ZIP archive.
4. Install the extracted `.whl` file using the interpreter for your virtual environment. NumPy is installed as a dependency.

### Linux and macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install /path/to/extracted-wheel.whl
.venv/bin/python -c "import covryn; print(covryn.__version__)"
```

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install 'C:\path\to\extracted-wheel.whl'
.\.venv\Scripts\python.exe -c "import covryn; print(covryn.__version__)"
```

Replace the example wheel path with the actual extracted filename. Pass the wheel itself to pip, not the artifact ZIP.

Artifacts are retained for **90 days**. Maintainers can use **Run workflow** to generate new artifacts. GitHub documents the download requirements in [Downloading workflow artifacts](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts).

## Python source installation

Source builds require Rust 1.87 or newer and a native linker/toolchain for the target platform. Package metadata accepts Python 3.10 and newer; the CI matrix currently verifies CPython 3.12.

```bash
git clone https://github.com/Abinavmoto/Covryn.git
cd Covryn
```

Create a virtual environment and install the package:

| Platform | Commands |
| --- | --- |
| Linux/macOS | `python3.12 -m venv .venv`, then `.venv/bin/python -m pip install .` |
| Windows | `py -3.12 -m venv .venv`, then `.\.venv\Scripts\python.exe -m pip install .` |

FilterPy is a test dependency, not a runtime dependency. To run the Python suite, use the environment's Python executable in place of `python` below:

```bash
python -m pip install ".[test]"
python -m unittest discover -s tests -v
python examples/tracking_demo.py
```

### Build a wheel locally

```bash
python -m pip install "maturin>=1.8,<2"
maturin build --release --locked --out dist
```

Run these commands with the virtual environment activated. The wheel is written to `dist/`. A local Linux build inherits its build environment's compatibility requirements; the CI workflow uses a manylinux 2.28 container for portable Linux wheels.

## Native Rust

The native library builds without Python:

```bash
cargo test --locked --no-default-features
cargo run --locked --release --example tracking
```

The default feature set is empty. Optional multi-object tracking reuses the existing numerical dependency and adds no detector, neural runtime, video or protocol dependency:

```bash
cargo test --locked --no-default-features --features tracking
cargo run --locked --release --features tracking --example multi_object_tracking
```

Python source builds and standard wheels enable `tracking` automatically. The native crate uses dynamic matrices and heap allocations; a small dependency set does not establish `no_std`, microcontroller, allocation-free or hard real-time support.

For a local checkout dependency, add the following to your application's `Cargo.toml` and adjust the path:

```toml
[dependencies]
filterpy-rust-core = { path = "../Covryn" }
nalgebra = "=0.34.1"
```

Add `features = ["tracking"]` to the `filterpy-rust-core` dependency when using its `tracking` module.

See the [API guide](API.md) for Python and Rust usage, and [Compatibility](COMPATIBILITY.md) for supported behavior.
