"""Score the standard pinned OC-SORT tracker on all seven MOT17 SDP training sequences."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from zipfile import ZipFile

from .evaluate import evaluate
from .run import SEQUENCES, file_hash, replay
from .setup_baselines import COMMITS, FILES, REPOS
from .video import SPLITS, factory


ARCHIVE_HASH = "0aa79322e91583369f42f17c4d79a0b145380d8732487bba59272048dc82b2b9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/MOT17Labels.zip"))
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/ocsort_sdp"))
    args = parser.parse_args()
    names = [s.replace("FRCNN", "SDP") for s in SEQUENCES]
    subsets = dict(sdp=SPLITS["alternate_detector"], sdp_extra=[s.replace("FRCNN", "SDP") for s in SPLITS["development"]])
    if file_hash(args.archive) != ARCHIVE_HASH:
        raise ValueError("Unexpected MOT17Labels.zip hash")
    sequences = {}
    with ZipFile(args.archive) as archive:
        for name in names:
            print(f"Replaying {name}", flush=True)
            info = replay(args.data / name, args.output, trackers=["ocsort"], factory=factory)
            for field, path in (("detector", "det/det.txt"), ("metadata", "seqinfo.ini"), ("labels", "gt/gt.txt")):
                if info[field + "_sha256"] != sha256(archive.read(f"train/{name}/{path}")).hexdigest():
                    raise ValueError(f"Changed {field} for {name}")
            sequences[name] = info

    scores = evaluate(args.data, args.output, names, ["ocsort"], benchmark="MOT17", subsets=subsets, include_tp=True)
    report = dict(
        dataset="MOT17 train / SDP public detections", group="all_sdp",
        python=platform.python_version(), platform=f"{platform.system()} {platform.machine()}",
        packages={k: version(k) for k in ("covryn", "trackeval", "numpy", "scipy", "lap", "filterpy")},
        archive=dict(file="MOT17Labels.zip", sha256=ARCHIVE_HASH),
        source=dict(repository=REPOS["ocsort"], commit=COMMITS["ocsort"], files_sha256=FILES["ocsort"]),
        ocsort=dict(det_thresh=0.5, use_byte=False),
        subsets=subsets, sequences=sequences, scores=scores,
    )
    path = args.output / "ocsort_sdp_results.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, summary in scores["ocsort"].items():
        print(name, summary)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
