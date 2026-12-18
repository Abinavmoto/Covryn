"""Adapters for the official ByteTrack and OC-SORT NumPy update paths.

All candidates arrive unchanged. Both implementations take scores > 0.5 for
the first association and 0.1 < score < 0.5 for the second (OC-SORT + BYTE).
ByteTrack's own birth threshold is 0.6. Exact boundary behavior, track
confirmation and returned boxes are left to each upstream implementation.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from .setup_baselines import sources


def _load(name):
    # Fresh package per sequence: both implementations keep class-level ID
    # counters. No sys.path edits, fake dependencies or global NumPy patches.
    files = sources(name)
    with TemporaryDirectory(prefix="_covryn_mot_") as directory:
        root = Path(directory)
        for filename, data in files.items():
            if name == "bytetrack":
                # These imports are unused in the pinned tracker files. Keep
                # the original cache intact and make sibling imports relative.
                data = data.replace(b"import torch\n", b"")
                data = data.replace(b"import torch.nn.functional as F\n", b"")
                data = data.replace(b"import cv2\n", b"")
                data = data.replace(b"from yolox.tracker import ", b"from . import ")
                # np.float was the built-in float alias (removed in NumPy 1.24).
                data = data.replace(b"dtype=np.float)", b"dtype=float)")
            elif filename == "ocsort.py":
                # Preserve the literal backslash in the upstream explanation
                # of velocity estimation without a Python 3.12 SyntaxWarning.
                data = data.replace(rb"observations \Delta t", rb"observations \\Delta t")
            (root / filename).write_bytes(data)

        # Load the tracker entry point as a private package so its relative
        # imports can see only these verified siblings. No cache .pyc is used.
        entry = "byte_tracker.py" if name == "bytetrack" else "ocsort.py"
        spec = spec_from_file_location(root.name, root / entry, submodule_search_locations=[str(root)])
        module = module_from_spec(spec)
        sys.modules[root.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            for key in tuple(sys.modules):
                if key == root.name or key.startswith(root.name + "."):
                    del sys.modules[key]
        return module


def build_tracker(name: str, fps: float, width: int, height: int):
    """Return a per-frame callable from N×5 xyxy+score to M×5 xyxy+ID."""
    if name not in ("bytetrack", "ocsort", "ocsort_byte"):
        raise ValueError(f"Unknown baseline {name!r}")
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise ValueError("Expected positive FPS and frame dimensions")
    module = _load("ocsort" if name == "ocsort_byte" else name)
    size = (height, width)
    if name == "bytetrack":
        args = SimpleNamespace(track_thresh=0.5, track_buffer=30, match_thresh=0.8, mot20=False)
        tracker = module.BYTETracker(args, frame_rate=fps)
    else:
        tracker = module.OCSort(det_thresh=0.5, use_byte=name == "ocsort_byte")

    def update(detections):
        # Both update() methods divide their input in place. Passing the
        # source dimensions twice makes that scale exactly 1, with a private
        # copy so one tracker can never alter another tracker's detections.
        rows = np.array(detections, dtype=np.float64, copy=True)
        if rows.ndim != 2 or rows.shape[1] != 5:
            raise ValueError("Expected (N, 5) xyxy+score, including (0, 5) for empty frames")
        result = tracker.update(rows, size, size)
        if name == "bytetrack":
            result = [(*track.tlbr, track.track_id) for track in result]
        return np.asarray(result, dtype=np.float64).reshape(-1, 5)

    return update
