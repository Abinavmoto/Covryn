"""Post-hoc detector sensitivity on the already evaluated MOT15 footage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YOLOX_SHA, YoloXNano

from ...baselines import build_tracker
from ...dense import check_inputs
from ...evaluate import evaluate
from ...run import file_hash, write_frame
from ...setup_baselines import COMMITS
from ..compare import decision
from ..extract import OUTPUT
from ..online import Online
from .inputs import CACHE, ROOT, SCENES
from .policy import PRIMARY, Comparison
from .score import per_video

KEYS = ("merged", "aligned_observed", PRIMARY, "ocsort")


def replay(name, *, root, target, models):
    cv2.setNumThreads(1)
    spec = SCENES[name]
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    source = YoloXNano(models / "yolox_nano.onnx")
    online = Online(width, height, fps, models)
    oc = build_tracker("ocsort", fps, width, height)
    compare = Comparison(width, height, fps)
    paths = {k: target / k / "data" / (name + ".txt") for k in KEYS}
    images, stream = sha256(), sha256()
    detections = queries = 0
    with ExitStack() as stack:
        files = {}
        for key, path in paths.items():
            path.parent.mkdir(exist_ok=True, parents=True)
            files[key] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        for t in range(1, spec["frames"] + 1):
            raw = (root / name / "img1" / f"{t:06d}.jpg").read_bytes()
            images.update(raw)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            people = [(*d["bbox"], d["confidence"]) for d in source.detect(image, threshold=.1)
                      if d["class_id"] == 0]
            det = np.array(people, dtype="<f8").reshape(-1, 5)
            det.flags.writeable = False
            detections += len(det)
            stream.update(len(det).to_bytes(4, "little"))
            stream.update(det.tobytes())
            write_frame(files["ocsort"], t, oc(det))
            rows, risk, chosen, zoom, other, _ = online.update(image, det)
            queries += len(chosen)
            results = compare.update(rows, risk, zoom, other)
            for key in KEYS[:-1]:
                report = results[key]
                obs = [(*b, k) for b, k in zip(report.boxes[report.keep], rows[report.keep, 1],
                                                strict=True)]
                obs.extend((*p[1:], p[0]) for p in report.predictions)
                write_frame(files[key], t, obs)
    if images.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError(f"Images changed for {name}")
    print("Replayed", name, flush=True)
    return dict(detections=detections, queries=queries, detections_sha256=stream.hexdigest(),
                output_sha256={k: file_hash(p) for k, p in paths.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    folder = args.out / "sensitivity"
    names = list(SCENES)
    job = partial(replay, root=args.root, target=folder, models=args.models)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = dict(zip(names, pool.map(job, names), strict=True))
    check_inputs(args.root, SCENES, names)
    scores = evaluate(args.root, folder, names, KEYS, benchmark="MOT15",
                      include_tp=True, include_frag=True)
    checks = decision({PRIMARY: scores[PRIMARY]}, scores["merged"], scores["ocsort"])[PRIMARY]
    for key in ("merged", "ocsort"):
        checks["video_vs_" + key] = per_video(scores[PRIMARY], scores[key])
    result = dict(benchmark="MOT15", post_hoc=True, lookahead=0, detector="YOLOX-Nano",
                  detector_sha256=YOLOX_SHA, threshold=.1, ocsort=COMMITS["ocsort"],
                  sequences=records, scores=scores, failures=checks)
    (args.out / "sensitivity.json").write_bytes(
        (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
