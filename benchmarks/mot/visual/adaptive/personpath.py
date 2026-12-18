"""Extract only the newly selected PersonPath22 train clips at annotated timestamps."""

import argparse
from pathlib import Path

import cv2

from ..holdout.inputs import check
from ..returning.personpath import prepare
from .features import specs


def convert(videos, annotations, out):
    for name, info in specs("person_new").items():
        video = videos / info["source"]
        annotation = annotations / (video.name + ".json")
        check(video, info["video_sha256"])
        check(annotation, info["annotation_sha256"])
        if prepare(video, annotation, out) != info:
            raise ValueError(f"Different PersonPath22 conversion for {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    convert(args.videos, args.annotations, args.out)
