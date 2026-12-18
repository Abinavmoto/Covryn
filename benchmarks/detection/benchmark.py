"""Reproduce the small COCO detector comparison. See README.md for scope."""
import argparse
from contextlib import redirect_stdout
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from examples.connectors.nanodet import CLASSES, NanoDet
from examples.connectors.yolox import YoloXNano

HERE = Path(__file__).resolve().parent
REPEATS = 3
WARMUP = 4


def assess(data, rows):
    """Standard COCO AP and micro counts from its per-category IoU=.50 matches."""
    with redirect_stdout(io.StringIO()):
        truth = COCO()
        truth.dataset = data
        truth.createIndex()
        evaluator = COCOeval(truth, truth.loadRes(rows), "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    matched = []
    for item in evaluator.evalImgs:
        if item and item["aRng"] == evaluator.params.areaRng[0]:
            matched.extend(zip(item["dtScores"], item["dtMatches"][0] > 0))
    quality = {"ap": float(evaluator.stats[0]), "ap50": float(evaluator.stats[1])}
    for cutoff in (0.1, 0.35, 0.50):
        picked = [ok for score, ok in matched if score >= cutoff]
        tp, total = int(sum(picked)), len(data["annotations"])
        quality[f"score_{cutoff:.2f}"] = dict(
            tp=tp, fp=len(picked) - tp, fn=total - tp,
            precision=tp / len(picked) if picked else 0, recall=tp / total,
        )
    return quality


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/coco32/val2017"))
    parser.add_argument("--nanodet", required=True, type=Path)
    parser.add_argument("--yolox", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/detectors.json"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = json.loads((HERE / "instances_val32.json").read_text())
    assert [c["name"] for c in data["categories"]] == list(CLASSES)
    frames = {}
    for info in data["images"]:
        content = (args.images / info["file_name"]).read_bytes()
        if hashlib.sha256(content).hexdigest() != info["sha256"]:
            raise ValueError("Mismatched image " + info["file_name"])
        frames[info["id"]] = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)

    cpu = platform.processor()
    if Path("/proc/cpuinfo").is_file():
        cpu = next((s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                    if s.startswith("model name")), cpu)
    result = dict(cpu=cpu, system=platform.system(), python=platform.python_version(),
                  numpy=np.__version__, opencv=cv2.__version__, ort=ort.__version__,
                  pycocotools=version("pycocotools"), threads=1, repeats=REPEATS, warmup=WARMUP,
                  image_ids=list(frames), ground_truth=len(data["annotations"]), models={})
    models, predictions = [], []
    for name, path, factory in [
        ("NanoDet · ORT", args.nanodet, NanoDet),
        ("YOLOX-Nano · ORT", args.yolox, YoloXNano),
        ("NanoDet · OpenCV", args.nanodet, lambda p: NanoDet(p, "opencv")),
    ]:
        start = perf_counter_ns()
        detector = factory(path)
        init_ms = (perf_counter_ns() - start) / 1e6
        result["models"][name] = dict(bytes=path.stat().st_size,
                                      sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                      init_ms=init_ms, samples_ms=[])
        for image in list(frames.values())[:WARMUP]:
            detector.detect(image)
        models.append(detector)
        predictions.append([])

    for repeat in range(REPEATS):
        for index, (image_id, image) in enumerate(frames.items()):
            for shift in range(len(models)):
                i = (index + repeat + shift) % len(models)
                start = perf_counter_ns()
                detections = models[i].detect(image)
                elapsed = (perf_counter_ns() - start) / 1e6
                result["models"][list(result["models"])[i]]["samples_ms"].append(elapsed)
                if repeat == 0:
                    for d in detections[:100]:
                        x, y, x2, y2 = d["bbox"]
                        predictions[i].append(dict(
                            image_id=image_id, category_id=data["categories"][d["class_id"]]["id"],
                            bbox=[x, y, x2 - x, y2 - y], score=d["confidence"],
                        ))
    for (name, entry), rows in zip(result["models"].items(), predictions):
        entry.update(assess(data, rows))
        entry["p50_ms"], entry["p95_ms"] = np.percentile(entry["samples_ms"], [50, 95]).tolist()
        print(name, {k: v for k, v in entry.items() if k != "samples_ms"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
