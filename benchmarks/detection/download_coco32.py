"""Fetch and verify the 32 COCO val2017 photos used for the detection benchmark.

See DATA.md for selection, attribution and usage. The photos remain local.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.request import urlopen

MANIFEST = Path(__file__).with_name("instances_val32.json")
MANIFEST_SHA256 = "e9a3bf85741b36eff6f224a8b7a038835f83f8683ffded763454ab9bd4381f74"
BASE_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/"
MAX_BYTES = 1_000_000  # The largest of these 32 files is 349,935 bytes.


def load_manifest() -> dict:
    """Verify the pinned labels and image checksums, allowing CRLF checkouts."""
    text = MANIFEST.read_text(encoding="utf-8")
    if sha256(text.encode("utf-8")).hexdigest() != MANIFEST_SHA256:
        raise ValueError(f"Checksum mismatch for {MANIFEST}")
    return json.loads(text)


def fetch(image: dict, output_dir: Path) -> int:
    """Verify an existing JPEG or fetch it from COCO. Return 1 for a new file."""
    name = image["file_name"]
    destination = output_dir / name
    if destination.exists():
        if (destination.stat().st_size <= MAX_BYTES
                and sha256(destination.read_bytes()).hexdigest() == image["sha256"]):
            return 0
        raise ValueError(f"Checksum mismatch for {destination}. Move it aside and retry.")

    for attempt in range(3):
        try:
            with urlopen(BASE_URL + name, timeout=30) as response:
                data = response.read(MAX_BYTES + 1)
            break
        except OSError as error:
            if attempt == 2:
                raise OSError(f"Could not download {name}: {error}") from error
            sleep(2 ** attempt)
    if len(data) > MAX_BYTES or sha256(data).hexdigest() != image["sha256"]:
        raise ValueError(f"Checksum mismatch downloading {name}")
    with destination.open("xb") as stream:
        stream.write(data)
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/coco32/val2017"),
        help="Directory for the JPEGs (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        images = load_manifest()["images"]
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            count = sum(pool.map(partial(fetch, output_dir=args.output_dir), images))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(images)} photos in {args.output_dir} ({count} downloaded).")


if __name__ == "__main__":
    main()
