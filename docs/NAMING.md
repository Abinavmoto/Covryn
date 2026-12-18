# Migrating to Covryn

Covryn began as FliterRs, a Rust implementation of part of the FilterPy
API. The [repository](https://github.com/Abinavmoto/Covryn), Python
distribution, Rust package and Rust library now share the name `covryn`.

| Interface | Previous | Current |
| --- | --- | --- |
| Python distribution | `filterpy-rust` | `covryn` |
| Python import | `filterpy_rust` | `covryn` or `filterpy_rust` |
| Native Python module | `filterpy_rust._core` | Unchanged |
| Cargo package | `filterpy-rust-core` | `covryn` |
| Rust library | `filterpy_rust_core` | `covryn` |

## Python

Start in a fresh virtual environment or uninstall the previous distribution
**before** installing the new one. Pip treats the two distribution names as
separate projects even though they own overlapping files. If both are
installed already, uninstall both and reinstall Covryn.

```sh
python -m pip uninstall filterpy-rust
```

Follow the [installation guide](INSTALLATION.md) and update requirements,
wheel filename patterns and `importlib.metadata.version("covryn")` lookups.
The separate upstream `filterpy` package can stay installed.

```python
import covryn
import filterpy_rust

assert covryn.KalmanFilter is filterpy_rust.KalmanFilter
assert covryn.MultiObjectTracker is filterpy_rust.MultiObjectTracker
assert covryn.__version__ == filterpy_rust.__version__
```

Both namespaces ship together. The `common`, `kalman`, `streaming`,
`tracking` and `sensor` modules share the original classes, functions
and pickle paths. Existing checkout commands under `examples.connectors`
delegate to the installed counting and replay modules.

## Rust

Replace the old dependency with `covryn` and use `covryn::KalmanFilter`.
If your manifest already has an alias named `covryn`, remove the old
`package = "filterpy-rust-core"` field. To keep source imports such as
`use filterpy_rust_core::KalmanFilter;`, use a Cargo alias instead.

```toml
[dependencies]
filterpy_rust_core = { package = "covryn", git = "https://github.com/Abinavmoto/Covryn.git", features = ["tracking"] }
```

## Historical records

Recorded results retain their original names and versions. Existing replay
identifiers, including `fliterrs-scalar-recovery-example-v1` and the
`filterpy_rust_version` metadata key, stay unchanged.
