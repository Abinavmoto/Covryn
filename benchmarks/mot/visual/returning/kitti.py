"""Prepare a fixed KITTI training subset for image extraction and TrackEval.

Use the original data_tracking_image_2.zip and data_tracking_label_2.zip,
with --source pointing at their shared training directory. No conversion of
annotation classes, coordinates, frame numbers or PNG contents is performed.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct


# Exclude 0013 and 0017 (MOT15). Order scenes with at least 100 Pedestrian
# rows by descending count, then ID. Keep whole scenes that fit both 3,000
# frames and 1,900,000,000 original image bytes. Freeze before inference.
# Values are (number of images, unfiltered Pedestrian rows).
SCENES = {
    "0019": (1059, 6088),
    "0016": (209, 2027),
    "0015": (376, 752),
    "0011": (373, 201),
    "0002": (233, 180),
}


def link(source, target):
    """Make reuse idempotent while refusing to overwrite unrelated files."""
    if target.exists():
        if not target.samefile(source):
            raise FileExistsError(target)
        return
    try:
        target.hardlink_to(source)
    except OSError:
        target.symlink_to(source.resolve(strict=True))


def prepare_scene(source, out, name):
    length, pedestrians = SCENES[name]
    labels = source / "label_02" / f"{name}.txt"
    raw = labels.read_bytes()
    if sum(row.split()[2] == b"Pedestrian" for row in raw.splitlines() if row.strip()) != pedestrians:
        raise ValueError(f"Unexpected KITTI label counts in {labels}")
    (out / "gt/label_02").mkdir(parents=True, exist_ok=True)
    link(labels, out / "gt/label_02" / labels.name)

    original = source / "image_02" / name
    if len(list(original.glob("*.png"))) != length:
        raise ValueError(f"Unexpected number of images in {original}")
    folder = out / name / "img1"
    folder.mkdir(parents=True, exist_ok=True)
    images = sha256()
    sizes = set()
    for t in range(length):
        path = original / f"{t:06d}.png"
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"):
            raise ValueError(f"Expected a KITTI PNG at {path}")
        sizes.add(struct.unpack_from(">II", data, 16))
        images.update(data)
        # The shared extractor reads 1-based filenames. KITTI stays 0-based.
        link(path, folder / f"{t + 1:06d}.png")
    if len(sizes) != 1:
        raise ValueError(f"Inconsistent KITTI image size in {original}")
    width, height = sizes.pop()
    # Historical field name. The digest covers concatenated original PNGs.
    return dict(width=width, height=height, fps=10, frames=length, extension="png",
                jpeg_sha256=images.hexdigest(), labels_sha256=sha256(raw).hexdigest())


def prepare(source, out):
    sequences = {name: prepare_scene(source, out, name) for name in SCENES}
    # Kitti2DBox reads field four as the number of frames, not the final index.
    seqmap = "".join(f"{name} empty 0 {spec['frames']}\n" for name, spec in sequences.items())
    (out / "gt/evaluate_tracking.seqmap.training").write_bytes(seqmap.encode("ascii"))
    (out / "manifest.json").write_bytes(
        (json.dumps({"sequences": sequences}, indent=2) + "\n").encode("ascii"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.out)
