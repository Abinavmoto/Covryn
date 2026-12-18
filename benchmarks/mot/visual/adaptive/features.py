"""Derive aligned appearance descriptors from verified images without labels."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from ...trials.streams import frames
from ..returning.replay import GROUPS as DEV, specs as previous
from .identity import DIM, describe

CACHE = Path("benchmark-output/adaptive")
HERE = Path(__file__).parent
HELD = ("dance_new", "person_new", "sports")
GROUPS = DEV + HELD


def specs(group):
    if group in DEV:
        return {name: dict(s, sequence=name) for name, s in previous(group).items()}
    if group not in HELD:
        raise ValueError("Unknown group")
    return json.loads((HERE / (group + ".json")).read_bytes())["sequences"]


def features(group, name, root, out):
    spec = specs(group)[name]
    target = out / group
    with np.load(target / (name + ".npz"), allow_pickle=False) as archive:
        rows = archive["rows"]
    pattern = f"{{:0{spec.get('digits', 6)}d}}.{spec.get('extension', 'jpg')}"
    digest, values = sha256(), []
    for t, obs in enumerate(frames(rows, spec["frames"]), 1):
        raw = (root / name / "img1" / pattern.format(t)).read_bytes()
        digest.update(raw)
        if len(obs):
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            values.append(describe(image, obs))
    if digest.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError("Wrong image stream")
    result = np.vstack(values) if values else np.empty((0, DIM))
    if result.shape != (len(rows), DIM):
        raise ValueError("Incomplete descriptor stream")
    np.save(target / (name + ".features.npy"), result, allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for scene in specs(args.group):
        features(args.group, scene, args.root, args.out)
