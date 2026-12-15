#!/usr/bin/env python3
"""Validate and install the one wheel produced by the current CI job.

Run from the repository root after ``maturin build --release --out dist``:
    python scripts/install_built_wheel.py --dist-dir dist

The installer itself uses only the standard library. The smoke check runs in an
isolated Python process outside the checkout and verifies both import namespaces,
their public submodules, and the native extension. The complete parity suite runs
separately in CI.
"""

from __future__ import annotations

import argparse
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
from zipfile import BadZipFile, ZipFile


EXPECTED_NAME = "filterpy-rust"
EXPECTED_VERSION = "0.1.0"
REQUIRED_FILES = (
    "filterpy_rust/__init__.py",
    "filterpy_rust/kalman.py",
    "filterpy_rust/common.py",
    "filterpy_rust/streaming.py",
    "filterpy_rust/tracking.py",
    "filterpy_rust/sensor.py",
    "covryn/__init__.py",
    "covryn/kalman.py",
    "covryn/common.py",
    "covryn/streaming.py",
    "covryn/tracking.py",
    "covryn/sensor.py",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "upstream.lock.json",
)


def find_wheel(dist_dir: Path) -> Path:
    """Refuse ambiguous build directories rather than picking an arbitrary wheel."""
    directory = dist_dir.resolve()
    wheels = sorted(path for path in directory.glob("*.whl") if path.is_file())
    if len(wheels) != 1:
        names = ", ".join(path.name for path in wheels) or "none"
        raise ValueError(
            f"Expected exactly one wheel in {directory}; found {len(wheels)}: {names}. "
            "Use the clean output directory for this platform's build."
        )
    return wheels[0]


def validate_wheel(wheel: Path) -> dict[str, str]:
    """Check the native payload, Python facade, notices and distribution identity."""
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        missing = [name for name in REQUIRED_FILES if name not in names]
        if missing:
            raise ValueError(f"Wheel is missing required files: {', '.join(missing)}")
        empty = [name for name in REQUIRED_FILES if archive.getinfo(name).file_size == 0]
        if empty:
            raise ValueError(f"Wheel contains empty required files: {', '.join(empty)}")

        extensions = [
            name for name in names
            if PurePosixPath(name).parent == PurePosixPath("filterpy_rust")
            and PurePosixPath(name).name.startswith("_core.")
            and PurePosixPath(name).suffix in {".so", ".pyd"}
        ]
        if len(extensions) != 1 or archive.getinfo(extensions[0]).file_size == 0:
            raise ValueError("Wheel must contain exactly one nonempty filterpy_rust/_core native extension")

        metadata_files = [
            name for name in names
            if len(PurePosixPath(name).parts) == 2
            and PurePosixPath(name).parts[0].endswith(".dist-info")
            and PurePosixPath(name).name == "METADATA"
        ]
        if len(metadata_files) != 1:
            raise ValueError("Wheel must contain exactly one distribution METADATA file")
        metadata = BytesParser(policy=policy.default).parsebytes(archive.read(metadata_files[0]))
        name = str(metadata.get("Name", ""))
        version = str(metadata.get("Version", ""))
        normalized_name = re.sub(r"[-_.]+", "-", name).lower()
        if normalized_name != EXPECTED_NAME or version != EXPECTED_VERSION:
            raise ValueError(
                f"Expected {EXPECTED_NAME} {EXPECTED_VERSION}; wheel declares {name!r} {version!r}"
            )
        corrupt = archive.testzip()
        if corrupt is not None:
            raise ValueError(f"Wheel failed its ZIP integrity check at {corrupt}")

    return {"name": name, "version": version, "extension": extensions[0]}


SMOKE_CHECK = r"""
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import filterpy_rust
import covryn
from filterpy_rust import _core
from covryn import KalmanFilter

checkout = Path(sys.argv[1]).resolve()
source = checkout / "python"
for entry in sys.path:
    if entry and Path(entry).resolve().is_relative_to(source):
        raise RuntimeError("Checkout Python sources are present on the smoke-check import path")

installed_modules = [filterpy_rust, covryn, _core]
for suffix in ("common", "kalman", "streaming", "tracking", "sensor"):
    preferred = import_module(f"covryn.{suffix}")
    legacy = import_module(f"filterpy_rust.{suffix}")
    installed_modules.extend((preferred, legacy))
    expected_exports = {
        name for name in filterpy_rust.__all__
        if getattr(legacy, name, None) is getattr(filterpy_rust, name)
    }
    if set(preferred.__all__) != expected_exports:
        raise RuntimeError(f"Public exports differ in covryn.{suffix}")
    for name in preferred.__all__:
        if getattr(preferred, name) is not getattr(legacy, name):
            raise RuntimeError(f"Object identity differs for covryn.{suffix}.{name}")

for module in installed_modules:
    installed_path = Path(module.__file__).resolve()
    if installed_path.is_relative_to(checkout):
        raise RuntimeError(f"Imported {module.__name__} from the checkout: {installed_path}")

for module in (filterpy_rust, covryn):
    if module.__version__ != sys.argv[2]:
        raise RuntimeError(f"Unexpected {module.__name__} version: {module.__version__}")
if covryn.__all__ != filterpy_rust.__all__:
    raise RuntimeError("Public exports differ between covryn and filterpy_rust")
for name in filterpy_rust.__all__:
    if getattr(covryn, name) is not getattr(filterpy_rust, name):
        raise RuntimeError(f"Object identity differs for covryn.{name}")

kf = KalmanFilter(dim_x=1, dim_z=1)
kf.x = np.array([[2.0]])
kf.P = np.array([[3.0]])
kf.F = np.array([[1.0]])
kf.Q = np.array([[0.5]])
kf.H = np.array([[1.0]])
kf.R = np.array([[0.5]])
kf.predict()
kf.update(4.0)
np.testing.assert_allclose(kf.x, [[3.75]], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(kf.P, [[0.4375]], rtol=1e-12, atol=1e-12)

print(f"Imported covryn {covryn.__version__} from {covryn.__file__}")
print(f"Legacy namespace: {filterpy_rust.__file__}")
print(f"Native extension: {_core.__file__}")
print("Installed-wheel imports, submodule identities, and Kalman smoke check passed.")
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=Path("dist"),
                        help="Directory containing exactly one wheel (default: dist)")
    args = parser.parse_args()
    try:
        wheel = find_wheel(args.dist_dir)
        manifest = validate_wheel(wheel)
    except (OSError, BadZipFile, ValueError) as error:
        parser.error(str(error))

    print(f"Validated wheel: {wheel}", flush=True)
    print(f"Distribution: {manifest['name']} {manifest['version']}", flush=True)
    print(f"Native payload: {manifest['extension']}", flush=True)
    print("Both Python namespaces, license, third-party notices and upstream lock are present.", flush=True)

    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "--force-reinstall", str(wheel)
    ])
    checkout = Path(__file__).resolve().parents[1]
    # -I ignores PYTHONPATH and user-site packages; the temporary cwd also keeps
    # the checkout away from imports. CI installs into the active environment.
    with tempfile.TemporaryDirectory(prefix="filterpy-rust-wheel-") as temporary:
        subprocess.check_call([
            sys.executable, "-I", "-c", SMOKE_CHECK,
            str(checkout), EXPECTED_VERSION,
        ], cwd=temporary)


if __name__ == "__main__":
    main()
