"""Run both trackers on identical immutable YOLOX inputs, without labels or crops."""

from hashlib import sha256

import cv2
import numpy as np
from covryn import MultiObjectTracker

from benchmarks.mot.baselines import build_tracker
from benchmarks.mot.visual.holdout.inputs import digest
from examples.connectors.yolox import YoloXNano


def extract(name, spec, folder, out, models):
    """Produce just the three arrays needed for a geometric correction replay."""
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    tracker = MultiObjectTracker.for_video(
        width=width, height=height, fps=fps, shared_motion=True, dense=False, unscored=False)
    oc = build_tracker("ocsort", fps, width, height)
    detector = YoloXNano(models / "yolox_nano.onnx")
    images, stream = sha256(), sha256()
    blocks = {k: [] for k in ("rows", "ocsort", "det")}
    digits = spec.get("digits", 6)
    extension = spec.get("extension", "jpg")
    for t in range(1, spec["frames"] + 1):
        raw = (folder / "img1" / f"{t:0{digits}d}.{extension}").read_bytes()
        images.update(raw)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (height, width, 3):
            raise ValueError(f"Image size mismatch for {name} frame {t}")
        people = [(*d["bbox"], d["confidence"]) for d in detector.detect(image, threshold=.1)
                  if d["class_id"] == 0]
        det = np.array(people, dtype="<f8").reshape(-1, 5)
        det.flags.writeable = False
        stream.update(len(det).to_bytes(4, "little"))
        stream.update(det.tobytes())
        boxes = det[:, :4].tolist()
        tracks = tracker.update((t - 1) / fps, boxes, scores=det[:, 4].tolist(),
                                class_ids=[1] * len(boxes))
        links = {a.track_id: a.detection_index for a in tracker.associations()}
        rows = np.array([(t, r.id, *r.bbox, 1, r.confidence, *boxes[links[r.id]],
                          round(r.age_s * fps) + 1) for r in tracks if r.confirmed and r.observed],
                        dtype=float).reshape(-1, 13)
        ref = oc(det)
        values = (rows, np.column_stack((np.full(len(ref), t), ref)),
                  np.column_stack((np.full(len(det), t), det)))
        for group, array in zip(blocks.values(), values, strict=True):
            group.append(array.copy())
    if images.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError("Image digest differs from source")
    arrays = {k: np.concatenate(v) for k, v in blocks.items()}
    out.mkdir(exist_ok=True, parents=True)
    path = out / (name + ".npz")
    np.savez(path.with_suffix(".partial.npz"), **arrays)
    path.with_suffix(".partial.npz").replace(path)
    print(name, digest(arrays), stream.hexdigest(), flush=True)
