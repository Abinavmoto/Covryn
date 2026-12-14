"""Download and validate the pinned Kaggle SKAB recording archive.

No dataset files are extracted or bundled with the library. Sensor values and
evaluation labels are kept separate. The source describes ``datetime`` as the
time a value was written to the database, without a timezone; relative times
here preserve that recorded clock and are not claimed to be acquisition times.

The dataset's declared license is AGPL-3.0, separate from this MIT-licensed
loader. Attribution, channel units and timestamp semantics are documented at:
https://www.kaggle.com/yuriykatser/skoltech-anomaly-benchmark-skab

``load_recordings`` verifies the exact version-1 ZIP by default. Passing
``verify_hash=False`` permits independent parser fixtures or an explicitly
unverified archive; it does not disable schema, size or value validation.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import io
import math
import os
from pathlib import Path, PurePosixPath
import tempfile
from urllib.request import Request, urlopen
import zipfile

import numpy as np


DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "yuriykatser/skoltech-anomaly-benchmark-skab?datasetVersionNumber=1"
)
DATASET_SHA256 = "f25251d08c21ecdb6654e2df6c54053baaea2c8263de45bfd05c4852eca89592"
DATASET_PAGE = "https://www.kaggle.com/yuriykatser/skoltech-anomaly-benchmark-skab"
CHANNEL_UNITS = {
    "Accelerometer1RMS": "g",
    "Accelerometer2RMS": "g",
    "Current": "A",
    "Pressure": "bar",
    "Temperature": "°C",
    "Thermocouple": "°C",
    "Voltage": "V",
    "Volume Flow RateRMS": "L/min",
}
MAX_ARCHIVE_BYTES = 30_000_000
MAX_UNCOMPRESSED_BYTES = 30_000_000
MAX_MEMBER_BYTES = 5_000_000
MAX_ARCHIVE_ENTRIES = 128
_CHUNK_BYTES = 128 * 1024
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
_NORMAL_RECORDING = "anomaly-free/anomaly-free.csv"
_LABELS = ("anomaly", "changepoint")


@dataclass(frozen=True)
class Recording:
    """One independent experiment; arrays are read-only owned snapshots.

    ``name`` is relative to ``SKAB/`` in the archive. ``timestamps`` are
    float64 seconds since ``absolute_start``. Only the eight sensor channels
    appear in ``values``; missing sensor cells are NaN. Labels are uint8 arrays
    or None, never measurements supplied to an estimator.
    """

    name: str
    timestamps: np.ndarray
    values: dict[str, np.ndarray]
    anomaly: np.ndarray | None
    changepoint: np.ndarray | None
    absolute_start: str


def _archive_hash(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"Dataset archive is not a regular file: {path}")
    if path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise ValueError(f"Dataset archive exceeds the {MAX_ARCHIVE_BYTES}-byte limit")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            size += len(chunk)
            if size > MAX_ARCHIVE_BYTES:
                raise ValueError("Dataset archive grew beyond the size limit while reading")
            digest.update(chunk)
    return digest.hexdigest()


def _require_hash(actual: str) -> None:
    if actual != DATASET_SHA256:
        raise ValueError(
            "SKAB version-1 archive SHA-256 mismatch: "
            f"expected {DATASET_SHA256}, received {actual}. "
            "The archive was not accepted; do not silently replace the pinned hash."
        )


def download_dataset(path: str | Path) -> Path:
    """Return a hash-verified local ZIP, downloading it if absent.

    An existing file with a mismatched digest is never overwritten. New
    downloads have a 30 MB limit and are committed only after hash verification;
    incomplete or rejected temporary files are removed.
    """
    path = Path(path)
    if path.exists():
        _require_hash(_archive_hash(path))
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".part",
            dir=path.parent, delete=False,
        ) as destination:
            temporary = Path(destination.name)
            request = Request(DATASET_URL, headers={"User-Agent": "FliterRs-IIoT-benchmark/0.1"})
            digest, size = hashlib.sha256(), 0
            with urlopen(request, timeout=30) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > MAX_ARCHIVE_BYTES:
                    raise ValueError("Dataset download Content-Length exceeds the size limit")
                while chunk := response.read(_CHUNK_BYTES):
                    size += len(chunk)
                    if size > MAX_ARCHIVE_BYTES:
                        raise ValueError("Dataset download exceeds the size limit")
                    digest.update(chunk)
                    destination.write(chunk)
            _require_hash(digest.hexdigest())
        # Preserve a file created by another process during the download.
        if path.exists():
            _require_hash(_archive_hash(path))
        else:
            os.replace(temporary, path)
        return path
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _csv_members(archive: zipfile.ZipFile) -> list[tuple[str, zipfile.ZipInfo]]:
    entries = archive.infolist()
    if len(entries) > MAX_ARCHIVE_ENTRIES:
        raise ValueError("Dataset ZIP contains too many entries")
    if sum(entry.file_size for entry in entries) > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("Dataset ZIP exceeds the uncompressed size limit")
    names: set[str] = set()
    members = []
    for entry in entries:
        if entry.orig_filename != entry.filename:
            raise ValueError(f"Dataset ZIP path was normalized: {entry.orig_filename!r}")
        parts = PurePosixPath(entry.filename).parts
        if ("\\" in entry.filename or not parts or parts[0] != "SKAB"
                or ".." in parts or PurePosixPath(entry.filename).is_absolute()):
            raise ValueError(f"Unexpected dataset ZIP path: {entry.filename!r}")
        if entry.filename in names:
            raise ValueError(f"Duplicate dataset ZIP entry: {entry.filename!r}")
        names.add(entry.filename)
        if entry.file_size > MAX_MEMBER_BYTES:
            raise ValueError(f"Dataset member exceeds the size limit: {entry.filename}")
        if entry.flag_bits & 1:
            raise ValueError(f"Encrypted dataset member is unsupported: {entry.filename}")
        if not entry.is_dir() and entry.filename.endswith(".csv"):
            name = "/".join(parts[1:])
            if not name:
                raise ValueError("Dataset CSV has no recording name")
            members.append((name, entry))
    if not members:
        raise ValueError("Dataset ZIP contains no CSV recordings")
    if len({name for name, _ in members}) != len(members):
        raise ValueError("Dataset ZIP contains duplicate normalized recording names")
    return sorted(members, key=lambda pair: pair[0])


def _sensor_value(text: str, context: str) -> float:
    if not text.strip():
        return math.nan
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{context}: invalid numeric sensor value {text!r}") from error
    if not math.isfinite(value):
        raise ValueError(f"{context}: sensor values must be finite; use a blank cell for missing data")
    return value


def _label_value(text: str, context: str) -> int:
    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"{context}: labels must be numeric 0 or 1") from error
    if value not in (0.0, 1.0):
        raise ValueError(f"{context}: labels must be numeric 0 or 1")
    return int(value)


def _readonly(values: list, dtype: np.dtype | type) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    array.setflags(write=False)
    return array


def _read_recording(archive: zipfile.ZipFile, name: str, entry: zipfile.ZipInfo) -> Recording:
    times: list[float] = []
    measurements: dict[str, list[float]] = {channel: [] for channel in CHANNEL_UNITS}
    labels: dict[str, list[int]] = {label: [] for label in _LABELS}
    first: datetime | None = None
    previous: datetime | None = None
    absolute_start = ""
    with archive.open(entry) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";", strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)):
            raise ValueError(f"{name}: duplicate CSV column names")
        columns = set(header)
        base = {"datetime", *CHANNEL_UNITS}
        labeled = base | set(_LABELS)
        if columns not in (base, labeled):
            raise ValueError(f"{name}: expected datetime, the eight sensor columns and both optional labels")
        has_labels = columns == labeled
        if not has_labels and name != _NORMAL_RECORDING:
            raise ValueError(f"{name}: only {_NORMAL_RECORDING} may omit labels")
        positions = {column: index for index, column in enumerate(header)}
        for row in reader:
            context = f"{name}:{reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{context}: row has {len(row)} fields; expected {len(header)}")
            stamp_text = row[positions["datetime"]]
            try:
                stamp = datetime.strptime(stamp_text, _TIME_FORMAT)
            except ValueError as error:
                raise ValueError(f"{context}: invalid datetime {stamp_text!r}") from error
            if stamp.strftime(_TIME_FORMAT) != stamp_text:
                raise ValueError(f"{context}: datetime must use YYYY-MM-DD hh:mm:ss")
            if previous is not None and stamp <= previous:
                raise ValueError(f"{context}: timestamps must be strictly increasing, without duplicates")
            if first is None:
                first, absolute_start = stamp, stamp_text
            times.append((stamp - first).total_seconds())
            previous = stamp
            for channel in CHANNEL_UNITS:
                measurements[channel].append(_sensor_value(row[positions[channel]], f"{context}:{channel}"))
            if has_labels:
                for label in _LABELS:
                    labels[label].append(_label_value(row[positions[label]], f"{context}:{label}"))
    if not times:
        raise ValueError(f"{name}: recording contains no observations")
    return Recording(
        name=name,
        timestamps=_readonly(times, np.float64),
        values={channel: _readonly(values, np.float64) for channel, values in measurements.items()},
        anomaly=_readonly(labels["anomaly"], np.uint8) if has_labels else None,
        changepoint=_readonly(labels["changepoint"], np.uint8) if has_labels else None,
        absolute_start=absolute_start,
    )


def load_recordings(path: str | Path, verify_hash: bool = True) -> list[Recording]:
    """Validate and read recordings in deterministic name order, without extraction.

    Raises ValueError for a changed pinned archive, malformed ZIP/schema,
    duplicate or decreasing timestamps, nonfinite nonblank sensor values,
    missing labels outside the normal recording, or nonbinary labels.
    """
    path = Path(path)
    actual_hash = _archive_hash(path)
    if verify_hash:
        _require_hash(actual_hash)
    try:
        with zipfile.ZipFile(path) as archive:
            return [_read_recording(archive, name, entry) for name, entry in _csv_members(archive)]
    except (zipfile.BadZipFile, UnicodeError, csv.Error) as error:
        raise ValueError(f"Invalid SKAB dataset archive: {error}") from error


def manifest(path: str | Path, recordings: list[Recording]) -> dict:
    """Describe source integrity, sensor units, clock gaps and separate labels.

    The actual hash and a matching-pin flag are always reported, including when
    a caller deliberately loaded independent fixtures with verification off.
    No archive path or local environment credentials are included.
    """
    path = Path(path)
    actual_hash = _archive_hash(path)
    with zipfile.ZipFile(path) as archive:
        members = _csv_members(archive)
        by_name = {name: entry for name, entry in members}
        if len(recordings) != len(members) or {record.name for record in recordings} != set(by_name):
            raise ValueError("Manifest recordings do not match the dataset archive members")
        details = []
        for record in sorted(recordings, key=lambda item: item.name):
            entry = by_name[record.name]
            with archive.open(entry) as stream:
                member_digest = hashlib.sha256()
                for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
                    member_digest.update(chunk)
            intervals = np.diff(record.timestamps)
            details.append({
                "name": record.name,
                "sha256": member_digest.hexdigest(),
                "uncompressed_bytes": entry.file_size,
                "rows": len(record.timestamps),
                "absolute_start": record.absolute_start,
                "duration_s": float(record.timestamps[-1]),
                "min_interval_s": float(intervals.min()) if intervals.size else None,
                "median_interval_s": float(np.median(intervals)) if intervals.size else None,
                "max_interval_s": float(intervals.max()) if intervals.size else None,
                "intervals_longer_than_one_second": int(np.sum(intervals > 1.0)),
                "missing_sensor_values": {
                    channel: int(np.isnan(values).sum()) for channel, values in record.values.items()
                },
                "labels_present": record.anomaly is not None,
                "anomaly_rows": None if record.anomaly is None else int(record.anomaly.sum()),
                "changepoint_rows": None if record.changepoint is None else int(record.changepoint.sum()),
            })
        return {
            "dataset": "Skoltech Anomaly Benchmark (SKAB)",
            "kaggle_dataset": "yuriykatser/skoltech-anomaly-benchmark-skab",
            "kaggle_version": 1,
            "dataset_page": DATASET_PAGE,
            "download_url": DATASET_URL,
            "declared_dataset_license": "AGPL-3.0",
            "archive_sha256": actual_hash,
            "expected_archive_sha256": DATASET_SHA256,
            "matches_pinned_archive": actual_hash == DATASET_SHA256,
            "archive_bytes": path.stat().st_size,
            "archive_entry_count": len(archive.infolist()),
            "recording_count": len(recordings),
            "total_rows": sum(len(record.timestamps) for record in recordings),
            "channel_count": len(CHANNEL_UNITS),
            "channel_units": dict(CHANNEL_UNITS),
            "timestamp_semantics": "database-write timestamps; timezone unspecified; relative seconds within each recording",
            "recordings": details,
        }
