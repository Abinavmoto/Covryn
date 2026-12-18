"""Fetch the two reference trackers once, without their detector stacks.

Run from the repository root with python -m benchmarks.mot.setup_baselines.
Set COVRYN_MOT_BASELINES to use a different cache or an offline copy.
An offline copy has the listed repository paths under bytetrack/ and ocsort/.
The benchmark itself reads only verified local files and never downloads code.
"""

from hashlib import sha256
import os
from pathlib import Path
from urllib.request import urlopen


DEFAULT_CACHE = Path(__file__).resolve().parents[2] / "benchmark-output" / "mot-baselines"
REPOS = {
    "bytetrack": "FoundationVision/ByteTrack",
    "ocsort": "noahcao/OC_SORT",
}
COMMITS = {
    "bytetrack": "d1bf0191adff59bc8fcfeaa0b33d3d1642552a99",
    "ocsort": "8462e7e729a93ccd3bd995c0a79a890336cb3a0b",
}

# Digests of unmodified raw files, including each repository's MIT license.
FILES = {
    "bytetrack": {
        "LICENSE": "e9d83751678cbaba6dfba902ea39215c423d93425e58f8450d6001f7261696f9",
        "yolox/tracker/basetrack.py": "c938afcf7c516bba4a77155c2499fcae6f926df7a2faa6f73a4be1b073f9bb2d",
        "yolox/tracker/byte_tracker.py": "7cecdcdd7998103969a4ba1772f4c9fb5560fd5eef05ca03e0d2df28346ca50b",
        "yolox/tracker/kalman_filter.py": "9842d0dd9957c97e312d42e5789441add55082066d87cc051ac768143a46eb39",
        "yolox/tracker/matching.py": "2f54bf0c183f577087391901562ae2bcd3c01633a3e077bd5d4168fafbd899a6",
    },
    "ocsort": {
        "LICENSE": "e9d83751678cbaba6dfba902ea39215c423d93425e58f8450d6001f7261696f9",
        "trackers/ocsort_tracker/association.py": "c009a78eaa1c35c1d61217506255051ba882a7b99f9505cdec64da474ff0fbd7",
        "trackers/ocsort_tracker/kalmanfilter.py": "165a2d5243f2b874e37d3a3ae8112402f5c53ddfb6eb6e2cddda3311c3a2cded",
        "trackers/ocsort_tracker/ocsort.py": "122cc1c27d3321eac0debdf3ba782b76d189e1ac878256b8291ffeb4314fa979",
    },
}


def sources(name, *, download=False):
    """Verify every file on each load. Never import directly from the cache."""
    root = Path(os.environ.get("COVRYN_MOT_BASELINES", DEFAULT_CACHE)) / name
    verified = {}
    for relative, expected in FILES[name].items():
        path = root / relative
        if path.is_file():
            data = path.read_bytes()
        elif download:
            url = f"https://raw.githubusercontent.com/{REPOS[name]}/{COMMITS[name]}/{relative}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
        else:
            raise FileNotFoundError(f"Missing {path}. Run python -m benchmarks.mot.setup_baselines")
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Remove it and rerun setup_baselines.")
        if download and not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if path.suffix == ".py":
            verified[path.name] = data
    return verified


if __name__ == "__main__":
    for name in REPOS:
        sources(name, download=True)
        print(f"Verified {REPOS[name]} at {COMMITS[name]}")
