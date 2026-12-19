"""Replay unseen truck clips using the benchmark checkout linked in README.md."""

import argparse
from collections import Counter
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np

from area_filter import AreaAdmission
from benchmarks.mot.industrial import earth, prepare_earth as source, replay, score
from benchmarks.mot.run import file_hash, write_frame
from benchmarks.mot.trials.streams import frames

HERE = Path(__file__).resolve().parent
CODES = ("153004", "143110", "151341")
NAMES = tuple("earth" + k for k in CODES)
SIZE = (source.WIDTH, source.HEIGHT, source.FPS)
LENGTH = source.COUNT
PREFIXES = (120, 3 * LENGTH // 4)
AREA = {"area": "covryn", "combined_area": "combined"}
METHODS = (*replay.METHODS, *AREA)


def images(data, code):
    for i in range(LENGTH):
        yield (data / "frames_ce" / code / f"{code}_I{i:05d}.jpg").read_bytes()


def extract(data, out, model):
    """Run the original detector on unmodified images, without reading labels."""
    cv2.setNumThreads(1)
    for code in CODES:
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "img1").mkdir()
            for t, raw in enumerate(images(data, code), 1):
                (folder / "img1" / f"{t:08d}.jpg").write_bytes(raw)
            full, _ = earth.extract(folder, model, LENGTH)
            short, _ = earth.extract(folder, model, PREFIXES[0])
            if not np.array_equal(short, full[full[:, 0] <= PREFIXES[0]]):
                raise ValueError("Detector prefix changed")
            np.save(out / f"earth{code}.npy", full, allow_pickle=False)


def fingerprint(data):
    seen, records = {}, {}
    for code in (*source.IMAGES, *CODES):
        digest, duplicates = sha256(), []
        for t, raw in enumerate(images(data, code)):
            digest.update(raw)
            key = sha256(raw).digest()
            if key in seen:
                duplicates.append([t, *seen[key]])
            seen.setdefault(key, (code, t))
        value = digest.hexdigest()
        if code in source.IMAGES:
            if value != source.IMAGES[code]:
                raise ValueError(f"Previous test images differ on {code}")
        else:
            records["earth" + code] = dict(jpeg_sha256=value, duplicates=duplicates)
    return records


def run(method, rows, length):
    if method not in AREA:
        return replay.run(method, rows, *SIZE, length)
    stats = Counter()
    update = replay.stream(AREA[method], *SIZE, stats)
    gate = AreaAdmission(*SIZE[:2])
    output = StringIO()
    for t, batch in enumerate(frames(rows, length), 1):
        proposals = update(batch[:, 1:])
        accepted = gate.update(proposals)
        write_frame(output, t, accepted)
        stats["area_withheld"] += len(proposals) - len(accepted)
        stats["reported"] += len(accepted)
    return output.getvalue().encode("ascii"), dict(stats)


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("ascii"))


def freeze(data, out):
    records = fingerprint(data)
    for name, record in records.items():
        path = out / (name + ".npy")
        raw = np.load(path, allow_pickle=False)
        if (raw.shape[1:] != (7,) or not np.isfinite(raw).all() or (raw[:, 1] != 7).any()
                or (np.diff(raw[:, 0]) < 0).any() or (raw[:, 0] < 1).any()
                or (raw[:, 0] > LENGTH).any() or (raw[:, 0] % 1).any()):
            raise ValueError(f"Invalid truck detections on {name}")
        rows = raw[:, [0, 2, 3, 4, 5, 6]]
        rows.setflags(write=False)
        methods = {}
        for method in METHODS:
            full, stats = run(method, rows, LENGTH)
            counts = {}
            for stop in PREFIXES:
                early, _ = run(method, rows[rows[:, 0] <= stop], stop)
                expected = b"".join(r for r in full.splitlines(True) if int(r.split(b",")[0]) <= stop)
                if early != expected:
                    raise ValueError(f"{method} changed {name} prefix at {stop}")
                counts[str(stop)] = len(early.splitlines())
            target = out / method / "data" / (name + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(full)
            methods[method] = dict(sha256=file_hash(target), prefix_reports=counts, **stats)
        record.update(frames=LENGTH, detections=len(rows), sha256=file_hash(path), methods=methods)
        print("Replayed", name, flush=True)
    dump(out / "frozen.json", records)


def verify(out):
    records = json.loads((HERE / "frozen.json").read_bytes())
    if set(records) != set(NAMES) or records != json.loads((out / "frozen.json").read_bytes()):
        raise ValueError("Holdout manifest differs")
    for name, record in records.items():
        if (set(record["methods"]) != set(METHODS)
                or file_hash(out / (name + ".npy")) != record["sha256"]):
            raise ValueError(f"Inputs differ on {name}")
        for method, info in record["methods"].items():
            if file_hash(out / method / "data" / (name + ".txt")) != info["sha256"]:
                raise ValueError(f"{method} predictions differ on {name}")
    return records


def evaluate(data, out):
    records = verify(out)
    root = out / "labels"
    annotations = data / "DetectionTrackingAnnotations.zip"
    if file_hash(annotations) != source.ANNOTATIONS:
        raise ValueError("Expected published annotation file")
    labels = {}
    with ZipFile(annotations) as archive:
        for name in NAMES:
            raw = archive.read(f"DetectionTrackingAnnotations/{name[5:]}.xml")
            rows = source.truck_labels(raw)
            dest = root / name / "gt" / "gt.txt"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(rows)
            (root / name / "seqinfo.ini").write_text(
                f"[Sequence]\nname={name}\nimDir=img1\nframeRate={source.FPS}\nseqLength={LENGTH}\n"
                f"imWidth={source.WIDTH}\nimHeight={source.HEIGHT}\nimExt=.jpg\n")
            labels[name] = dict(sha256=file_hash(dest), identities=len({r.split(b",")[1]
                                                                      for r in rows.splitlines()}))
    # Reuse the original scoring rules, substituting only the frozen clips and controls.
    score.PRIMARY = NAMES
    score.SOURCES = {name: (name, 7, *SIZE, LENGTH) for name in NAMES}
    score.METHODS = METHODS
    scores, paired = score.score_group(root, out, NAMES, 2)
    failures = {k: score.regressions(scores, paired, records, k) for k in paired}
    report = dict(labels=labels, scores=scores, paired=paired, failures=failures,
                  coverage={n: score.coverage(out, root, n) for n in NAMES})
    dump(out / "results.json", report)
    for method, values in scores.items():
        print(method, values[score.POOLED])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["extract", "freeze", "score"])
    parser.add_argument("--data", type=Path, default=Path("data/Data"))
    parser.add_argument("--out", type=Path, default=Path("benchmark-output/holdout"))
    parser.add_argument("--model", type=Path, default=Path("benchmark-output/visual/models/yolox_nano.onnx"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "extract":
        extract(args.data, args.out, args.model)
    elif args.stage == "freeze":
        freeze(args.data, args.out)
    else:
        evaluate(args.data, args.out)
