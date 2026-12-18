"""Shared detection frame types and JSONL parsing for tracking and counting."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    class_id: int | None = None
    # Evaluation metadata only. This field is never passed to the tracker.
    reference_id: str | None = None


@dataclass(frozen=True)
class Frame:
    timestamp_s: float
    detections: tuple[Detection, ...]


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def parse_frame(payload: dict) -> Frame:
    """Validate one JSON frame; absent detections must be an explicit empty list."""
    if not isinstance(payload, dict):
        raise ValueError("each frame must be a JSON object")
    timestamp = _number(payload.get("timestamp_s"), "timestamp_s")
    if timestamp < 0:
        raise ValueError("timestamp_s must be nonnegative")
    detections = payload.get("detections")
    if not isinstance(detections, list):
        raise ValueError("detections must be a list, including [] for an empty frame")
    parsed = []
    for index, detection in enumerate(detections):
        prefix = f"detection {index}"
        if not isinstance(detection, dict):
            raise ValueError(f"{prefix} must be a JSON object")
        bbox = detection.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"{prefix} bbox must be [left, top, right, bottom]")
        bbox = tuple(_number(value, f"{prefix} bbox") for value in bbox)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"{prefix} bbox must have positive width and height")
        confidence = _number(detection.get("confidence", 1.0), f"{prefix} confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{prefix} confidence must be in [0, 1]")
        class_id = detection.get("class_id")
        if class_id is not None and (
            isinstance(class_id, bool) or not isinstance(class_id, int)
            or not 0 <= class_id <= 2**32 - 1
        ):
            raise ValueError(f"{prefix} class_id must be an unsigned 32-bit integer or null")
        reference_id = detection.get("reference_id")
        if reference_id is not None and (
            not isinstance(reference_id, str) or not reference_id
        ):
            raise ValueError(f"{prefix} reference_id must be a nonempty string or null")
        parsed.append(Detection(bbox, confidence, class_id, reference_id))
    return Frame(timestamp, tuple(parsed))


def read_records(path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            yield json.loads(line)
