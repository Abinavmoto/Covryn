# Install FliterRs 0.1.0

The repository is named **FliterRs**. The Python import is **`filterpy_rust`**, and the built Python distribution is **`filterpy-rust`**. No package has been published to PyPI or crates.io by this project. Install the wheel from this repository or build from this source.

## Prebuilt wheels: no Rust compiler required

1. Sign in to GitHub and open the [verify workflow](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml).
2. Choose a successful **main branch** run and check its commit. At the bottom of its summary, download the artifact that matches your machine and Python interpreter.
3. Extract the downloaded ZIP. It contains one `.whl` file.
4. Use a **64-bit CPython 3.12** virtual environment and install that exact file. Pip installs NumPy automatically.

| Artifact | Required interpreter and platform |
| --- | --- |
| `wheel-cp312-Linux-X64` | CPython 3.12, Linux x86-64, glibc 2.28 or newer; excludes Alpine/musl |
| `wheel-cp312-Windows-X64` | CPython 3.12, 64-bit Windows on x86-64 |
| `wheel-cp312-macOS-ARM64` | CPython 3.12, macOS on Apple Silicon; excludes Intel Macs |

Use the `.whl` file itself as the pip argument, not the enclosing artifact ZIP. The wheel's filename records its interpreter, ABI and platform requirements. Pip rejects a wheel that does not match your environment.

### Linux or macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install /absolute/path/to/downloaded-wheel.whl
python -c "import filterpy_rust; print(filterpy_rust.__version__)"
```

Replace `/absolute/path/to/downloaded-wheel.whl` with the actual extracted filename.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install 'C:\path\to\downloaded-wheel.whl'
.\.venv\Scripts\python.exe -c "import filterpy_rust; print(filterpy_rust.__version__)"
```

Replace the quoted wheel path with its actual location. Explicitly invoking the virtual environment's Python avoids any PowerShell activation-policy change.

Artifacts are retained for 90 days. A maintainer can select **Run workflow** on the verify page to build fresh artifacts, or use the source-install route below. These are CI builds rather than a package-registry release. GitHub's [artifact download documentation](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/download-workflow-artifacts) explains sign-in and download requirements.

## Build from source

A source build requires Rust and the platform's native linker/build tools. The native crate declares Rust 1.87 or newer; the observed CI uses current stable Rust. CPython 3.12 is the verified Python version. Project metadata allows Python 3.10+, but other versions have not yet been exercised by this workflow.

```bash
git clone https://github.com/Abinavmoto/FliterRs.git
cd FliterRs
python -m pip install ".[test]"
python -m unittest discover -s tests -v
python examples/tracking_demo.py
```

Run these commands inside a virtual environment. The `test` extra installs FilterPy 1.4.5 and its scientific-Python dependencies to act as the independent numerical reference. An ordinary runtime install, `python -m pip install .`, needs NumPy and the native extension; FilterPy is not a runtime dependency.

To build a wheel locally without installing it:

```bash
python -m pip install "maturin>=1.8,<2"
maturin build --release --locked --out dist
```

A local Linux build is compatible with the system it was built for; it does not automatically gain the portable manylinux 2.28 guarantee of the CI container build.

## Run the native Rust example

```bash
cargo test --locked --no-default-features
cargo run --locked --release --example tracking
```

This route uses the native library without Python. The [compatibility contract](COMPATIBILITY.md) defines the supported algorithm subset and numerical assumptions.
