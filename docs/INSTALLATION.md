# Installing Covryn

Choose a prebuilt wheel for a Python installation without Rust. For a build
that has no published release yet, use its CI wheel or install from source.
If you installed the older `filterpy-rust` distribution, read the
[migration guide](NAMING.md) before upgrading.

## Python wheels

Use a fresh virtual environment. Run the commands for your system, then use
`python` in the activated environment for the rest of this guide.

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Get the wheel for your operating system and CPU from
[GitHub Releases](https://github.com/Abinavmoto/Covryn/releases) when the
version is published. Public release downloads require no GitHub sign-in.
For unreleased builds, open the [verify workflow](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml),
choose a successful run for your commit, sign in and extract the matching
artifact ZIP. CI keeps these wheels for 90 days.

| CI artifact | Platform |
| --- | --- |
| `wheel-cp310-abi3-Linux-X64` | Linux x86-64, glibc 2.28+ |
| `wheel-cp310-abi3-Linux-ARM64` | Linux aarch64, glibc 2.28+ |
| `wheel-cp310-abi3-Windows-X64` | Windows x86-64 |
| `wheel-cp310-abi3-macOS-ARM64` | macOS Apple Silicon |

The `cp310-abi3` tag uses CPython's stable ABI, starting at Python 3.10.
CI exercises the Linux x86-64 wheel on standard CPython 3.10–3.14 and
the other wheels on 3.12. Use a regular GIL-enabled interpreter. Linux ARM64
CI covers installation on a hosted runner. Jetson device performance and
camera integration require separate testing. Alpine, Intel macOS and other
platforms without a matching wheel require a source build.

Install the downloaded file using its actual path. Pip installs NumPy.
FilterPy, OpenCV, detector weights and a GPU are unnecessary for this demo.

```sh
python -m pip install /path/to/covryn-wheel.whl
python -c "import covryn; print(covryn.__version__)"
python -m covryn.count --demo
```

For a release already on PyPI, replace the first line with
`python -m pip install --only-binary=:all: covryn`. That option prevents
an unexpected local compilation. Check that the release belongs to
[Abinavmoto/Covryn](https://github.com/Abinavmoto/Covryn) before installing.

### Check counting and replay

The demo prints two JSON events and a summary of one crossing in each
direction. From any directory, replay a JSONL export from the
[browser demo](https://abinavmoto.github.io/Covryn/) using the same environment.

```sh
covryn-replay detections.jsonl > tracks.jsonl
covryn-count detections.jsonl > events.jsonl
```

The equivalent module commands are `python -m covryn.replay` and
`python -m covryn.count`. Both commands read the original detections.
See [counting rules](../examples/connectors/COUNTING.md) for the file
format, evidence window and limitations. Running a detector on video
requires the [optional connector dependencies](../examples/connectors/README.md).

## Build from source

Use Rust 1.87 or newer, the platform's native linker, Git and Python 3.10+
with an activated virtual environment. Select the branch or tag you want
before installing.

```bash
git clone https://github.com/Abinavmoto/Covryn.git
cd Covryn
python -m pip install .
python -m covryn.count --demo
```

To build distributable files, start with a clean `dist/` directory.

```bash
python -m pip install maturin==1.16.0
maturin build --release --locked --out dist
maturin sdist --out dist
python scripts/install_built_wheel.py --dist-dir dist
```

The verification script reinstalls the wheel and checks both namespaces,
the native extension, a numerical update and both CLIs outside the checkout.
Use a disposable virtual environment. A local Linux build inherits your
build host's glibc requirements. CI uses manylinux 2.28 containers.
See [contributor setup](../CONTRIBUTING.md) for the numerical test suite.

## Native Rust

For a checkout dependency, point your application's `Cargo.toml` at the
repository. Remove `features = ["tracking"]` for estimation only.

```toml
[dependencies]
covryn = { path = "../Covryn", features = ["tracking"] }
nalgebra = "=0.34.1"
```

The default feature set is empty. Native tracking adds no dependencies.
The crate uses the standard library and heap allocation. It provides no hard
real-time guarantees. Python wheels enable tracking automatically.

```bash
cargo test --locked --no-default-features
cargo test --locked --features tracking
cargo run --locked --release --example tracking
cargo run --locked --release --features tracking --example multi_object_tracking
```

See the [API guide](API.md#native-rust), [compatibility notes](COMPATIBILITY.md)
and [release instructions](RELEASING.md).
