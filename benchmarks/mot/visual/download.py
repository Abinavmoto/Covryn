"""Read selected official MOT17 or MOT20 JPEGs by ZIP member, with bounded memory.

Read the MOTChallenge terms before obtaining the data. Requires curl with
HTTP range support. The defaults cover the nine cameras in this experiment.
"""

import argparse
from hashlib import sha256
import io
from pathlib import Path
import subprocess
from zipfile import ZipFile

ARCHIVES = {
    "MOT17": (5_860_214_001, "b2b32e6c7a850da43b252a4e306a862a3ff5405238b5a1b0bf3ffc4ce90b1d56",
              {"02": 600, "04": 1050, "05": 837, "09": 525, "10": 654, "11": 900, "13": 750}),
    "MOT20": (5_028_926_248, "7c3dba9b7e54482d7d5b2348991ab10fe97b53f712e771a107aa33260373ee6a",
              {"01": 429, "02": 2782}),
}


def fetch(url, start, stop):
    data = subprocess.check_output([
        "curl", "-fsSL", "--retry", "4", "--max-time", "120",
        "--range", f"{start}-{stop - 1}", "--max-filesize", str(stop - start), url,
    ])
    if len(data) != stop - start:
        raise ValueError(f"Expected bytes [{start}, {stop})")
    return data


class Window(io.BytesIO):
    """Expose a single archive range at its original file offsets."""

    def fill(self, url, start, stop):
        self.start = start
        super().seek(0)
        self.truncate()
        self.write(fetch(url, start, stop))

    def tell(self):
        return self.start + super().tell()

    def seek(self, offset, whence=0):
        if whence == 0:
            offset -= self.start
        return super().seek(offset, whence) + self.start


def groups(images, ends, limit=24_000_000):
    batch = []
    for entry in sorted(images, key=lambda image: image.header_offset):
        if batch and ends[entry.header_offset] - batch[0].header_offset > limit:
            yield batch
            batch = []
        batch.append(entry)
    if batch:
        yield batch


def download(data, dataset, scenes):
    size, fingerprint, counts = ARCHIVES[dataset]
    url = f"https://motchallenge.net/data/{dataset}.zip"
    with Window() as stream:
        stream.fill(url, size - 4_000_000, size)
        if sha256(stream.getbuffer()).hexdigest() != fingerprint:
            raise ValueError(f"{dataset} archive index changed")
        with ZipFile(stream) as archive:
            offsets = sorted(entry.header_offset for entry in archive.infolist())
            ends = dict(zip(offsets, offsets[1:] + [archive.start_dir]))
            for scene in scenes:
                suffix = "-FRCNN" if dataset == "MOT17" else ""
                prefix = f"{dataset}/train/{dataset}-{scene}{suffix}/img1"
                images = [archive.getinfo(f"{prefix}/{frame:06d}.jpg")
                          for frame in range(1, counts[scene] + 1)]
                (data / prefix).mkdir(exist_ok=True, parents=True)
                for batch in groups(images, ends):
                    stream.fill(url, batch[0].header_offset, ends[batch[-1].header_offset])
                    for entry in batch:
                        jpg = archive.read(entry)  # Standard library verifies CRC32.
                        path = data / entry.filename
                        if path.exists():
                            if path.read_bytes() != jpg:
                                raise ValueError(f"Existing image differs at {path}")
                        else:
                            path.write_bytes(jpg)
                digest = sha256()
                for entry in images:
                    digest.update((data / entry.filename).read_bytes())
                print(prefix, len(images), digest.hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("dataset", choices=ARCHIVES)
    parser.add_argument("--scene", action="append")
    args = parser.parse_args()
    available = ARCHIVES[args.dataset][2]
    if set(args.scene or []) - available.keys():
        parser.error(f"Select from {list(available)}")
    download(args.data, args.dataset, args.scene or available)
