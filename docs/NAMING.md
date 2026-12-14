# Covryn naming and compatibility

**Covryn** is the project name and preferred Python namespace. The project was
previously called **FliterRs**. The transition adds an import namespace while
preserving existing integrations. The canonical repository is
[`Abinavmoto/Covryn`](https://github.com/Abinavmoto/Covryn). The repository rename
is complete; existing branches, pull requests and history are retained.

## Package identities

| Interface | Name or location | Compatibility |
| --- | --- | --- |
| Project name | Covryn | Used in current documentation and package descriptions |
| Preferred Python import | `covryn` | Included in the same wheel as the existing namespace |
| Existing Python import | `filterpy_rust` | Supported with the same public classes and functions |
| Python distribution | `filterpy-rust` | Unchanged in wheel filenames and package metadata |
| Native Python extension | `filterpy_rust._core` | Unchanged |
| Cargo package | `filterpy-rust-core` | Unchanged |
| Rust library name | `filterpy_rust_core` | Unchanged; consumers can select a dependency alias |
| GitHub repository | [`Abinavmoto/Covryn`](https://github.com/Abinavmoto/Covryn) | Renamed from `Abinavmoto/FliterRs`; history and pull requests retained |

The project is distributed through source builds and CI wheels. This change does
not publish a package to PyPI or crates.io. Follow the [installation guide](INSTALLATION.md)
to install the current build.

## Python imports

New code can use the preferred namespace:

```python
from covryn import StreamingKalmanFilter, MultiObjectTracker, ScalarSensorFilter
from covryn.common import Q_continuous_white_noise
from covryn.tracking import TwoStageConfig
```

Existing imports continue to work. The namespaces expose the same objects:

```python
import covryn
import filterpy_rust

assert covryn.StreamingKalmanFilter is filterpy_rust.StreamingKalmanFilter
assert covryn.__version__ == filterpy_rust.__version__
assert covryn.__all__ == filterpy_rust.__all__
```

The `common`, `kalman`, `streaming`, `tracking` and `sensor` submodules are available
under both namespaces. Classes and functions retain their original defining
module paths; the alias does not create wrapper classes or change type identity.
Existing imports receive no deprecation warning in this release.

The wheel installer checks both namespaces outside the checkout, including their
versions, public exports, submodules and object identities:

```bash
python scripts/install_built_wheel.py --dist-dir dist
```

## Rust dependency alias

Use Cargo's
[`package` dependency alias](https://doc.rust-lang.org/cargo/reference/specifying-dependencies.html#renaming-dependencies-in-cargotoml)
to adopt the project name in a consumer without changing the upstream package:

```toml
[dependencies]
covryn = { package = "filterpy-rust-core", git = "https://github.com/Abinavmoto/Covryn.git" }
nalgebra = "=0.34.1"
```

This makes the library available as `covryn` in that consumer:

```rust
use covryn::KalmanFilter;
```

Add `features = ["tracking"]` to the dependency to enable native multi-object
tracking. Existing `filterpy-rust-core` dependency declarations and
`use filterpy_rust_core::...` imports remain valid. Examples inside this repository
continue to use the library's declared name.

## Existing clones and automation

Update an existing checkout's remote to use the canonical repository URL:

```bash
git remote set-url origin https://github.com/Abinavmoto/Covryn.git
```

Repository links, badges and source dependency examples use this address.
Existing Python requirements, wheel filenames and native crate names remain
unchanged. Installing this project still installs the `filterpy-rust`
distribution; the preferred import name does not imply a separate `covryn`
package on a public registry.

## Historical records and replay compatibility

Historical benchmark records retain their original names, versions, source paths
and measured values. Some development records include an earlier working
namespace; they describe that measured build rather than the current package.
The rename does not turn historical timings into measurements of a new build.

Existing replay identifiers also remain stable. In particular, the scalar
recovery example retains the `fliterrs-scalar-recovery-example-v1` format and
the `filterpy_rust_version` metadata key. Consumers can adopt the Covryn imports
without changing parsers for those existing outputs.
