"""SKAB ingestion contracts tested with tiny synthetic ZIP fixtures, offline."""

import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import zipfile

import numpy as np

from benchmarks import iiot_skab_data as data


class SkabDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.archive = Path(self.temporary.name) / "fixture.zip"

    @staticmethod
    def row(timestamp="2020-02-08 13:30:47", **updates):
        result = {"datetime": timestamp, **{channel: "1.25" for channel in data.CHANNEL_UNITS},
                  "anomaly": "0.0", "changepoint": "0.0"}
        result.update(updates)
        return result

    @staticmethod
    def csv_text(rows, *, labels=True, header=None):
        if header is None:
            header = ["datetime", *data.CHANNEL_UNITS]
            if labels:
                header += ["anomaly", "changepoint"]
        stream = io.StringIO(newline="")
        writer = csv.writer(stream, delimiter=";", lineterminator="\n")
        writer.writerow(header)
        for row in rows:
            writer.writerow([row.get(column, "") for column in header])
        return stream.getvalue()

    def write_zip(self, entries):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(self.archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for name, text in entries:
                    # Construct raw member names: ZipInfo(name) would repair
                    # backslash fixtures to forward slashes on Windows.
                    info = zipfile.ZipInfo()
                    info.filename = info.orig_filename = name
                    archive.writestr(info, text, compress_type=zipfile.ZIP_DEFLATED)
        return self.archive

    def one_recording(self, rows, *, name="SKAB/valve1/0.csv", labels=True, header=None):
        return self.write_zip([(name, self.csv_text(rows, labels=labels, header=header))])

    def load(self):
        return data.load_recordings(self.archive, verify_hash=False)

    def test_real_clock_gaps_missing_cells_labels_and_deterministic_order(self):
        rows = [self.row(), self.row("2020-02-08 13:30:50", Pressure=" ", anomaly="1", changepoint="1")]
        self.write_zip([
            ("SKAB/valve1/0.csv", self.csv_text(rows)),
            ("SKAB/anomaly-free/anomaly-free.csv", self.csv_text(rows, labels=False)),
        ])
        normal, labeled = self.load()
        self.assertEqual([normal.name, labeled.name], ["anomaly-free/anomaly-free.csv", "valve1/0.csv"])
        np.testing.assert_array_equal(labeled.timestamps, [0.0, 3.0])
        self.assertEqual(labeled.absolute_start, "2020-02-08 13:30:47")
        self.assertEqual(set(labeled.values), set(data.CHANNEL_UNITS))
        self.assertNotIn("anomaly", labeled.values)
        self.assertIn("Volume Flow RateRMS", labeled.values)
        self.assertTrue(np.isnan(labeled.values["Pressure"][1]))
        np.testing.assert_array_equal(labeled.anomaly, [0, 1])
        np.testing.assert_array_equal(labeled.changepoint, [0, 1])
        self.assertIsNone(normal.anomaly)
        self.assertIsNone(normal.changepoint)
        self.assertEqual(list(Path(self.temporary.name).iterdir()), [self.archive])

    def test_duplicate_or_decreasing_timestamps_are_rejected_without_sorting(self):
        for later in ("2020-02-08 13:30:47", "2020-02-08 13:30:46"):
            with self.subTest(later=later):
                self.one_recording([self.row(), self.row(later)])
                with self.assertRaisesRegex(ValueError, "strictly increasing"):
                    self.load()

    def test_malformed_datetime_and_nonfinite_sensor_tokens_are_rejected(self):
        for stamp in ("", "2020-02-30 13:30:47", "2020-02-08T13:30:47Z"):
            with self.subTest(timestamp=stamp):
                self.one_recording([self.row(stamp)])
                with self.assertRaisesRegex(ValueError, "datetime"):
                    self.load()
        for value in ("inf", "-inf", "nan", "1e309", "broken"):
            with self.subTest(value=value):
                self.one_recording([self.row(Pressure=value)])
                with self.assertRaisesRegex(ValueError, "Pressure"):
                    self.load()

    def test_only_normal_recording_can_omit_both_binary_labels(self):
        self.one_recording([self.row()], labels=False)
        with self.assertRaisesRegex(ValueError, "may omit labels"):
            self.load()
        for value in ("", "2", "0.5", "inf", "nan"):
            with self.subTest(value=value):
                self.one_recording([self.row(anomaly=value)])
                with self.assertRaisesRegex(ValueError, "labels must"):
                    self.load()
        self.one_recording([self.row()], name="SKAB/anomaly-free/anomaly-free.csv",
                           header=["datetime", *data.CHANNEL_UNITS, "anomaly"])
        with self.assertRaisesRegex(ValueError, "eight sensor columns"):
            self.load()

    def test_duplicate_missing_or_extra_columns_and_bad_row_width_fail(self):
        header = ["datetime", *data.CHANNEL_UNITS, "anomaly", "changepoint"]
        for invalid in (header + ["Current"], header[:-3] + header[-2:], header + ["unknown"]):
            with self.subTest(header=invalid):
                self.one_recording([self.row()], header=invalid)
                with self.assertRaises(ValueError):
                    self.load()
        for tail in ("\n", ";extra\n"):
            with self.subTest(tail=tail):
                text = self.csv_text([self.row()]).rstrip("\n")
                text = text.rsplit(";", 1)[0] + tail if tail == "\n" else text + tail
                self.write_zip([("SKAB/valve1/0.csv", text)])
                with self.assertRaisesRegex(ValueError, "fields"):
                    self.load()
        self.one_recording([])
        with self.assertRaisesRegex(ValueError, "no observations"):
            self.load()

    def test_unsafe_duplicate_and_oversized_archive_members_are_rejected(self):
        text = self.csv_text([self.row()])
        for name in ("../escape.csv", "SKAB/../escape.csv", "/SKAB/valve1/0.csv", "SKAB\\valve1\\0.csv"):
            with self.subTest(name=name):
                self.write_zip([(name, text)])
                with zipfile.ZipFile(self.archive) as archive:
                    self.assertEqual(archive.infolist()[0].orig_filename, name)
                with self.assertRaisesRegex(ValueError, "ZIP path"):
                    self.load()
        self.write_zip([("SKAB/valve1/0.csv", text), ("SKAB/valve1/0.csv", text)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.load()
        self.one_recording([self.row()])
        with patch.object(data, "MAX_UNCOMPRESSED_BYTES", 10):
            with self.assertRaisesRegex(ValueError, "uncompressed size"):
                self.load()

    def test_raw_paths_are_rejected_after_windows_read_normalization(self):
        raw_name = "SKAB\\valve1\\0.csv"
        self.one_recording([self.row()], name=raw_name)
        # Exercise ZipInfo's Windows read normalization on every CI platform.
        # The patch is scoped to reading; the archive contains the raw name.
        with patch.object(zipfile.os, "sep", "\\"):
            with zipfile.ZipFile(self.archive) as archive:
                entry = archive.infolist()[0]
                self.assertEqual(entry.orig_filename, raw_name)
                self.assertEqual(entry.filename, "SKAB/valve1/0.csv")
            with self.assertRaisesRegex(ValueError, "ZIP path"):
                self.load()

    def test_pinned_hash_is_required_by_default_and_cache_is_never_overwritten(self):
        self.one_recording([self.row()])
        original = self.archive.read_bytes()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            data.load_recordings(self.archive)
        with patch.object(data, "urlopen", side_effect=AssertionError("Network must not be used")):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                data.download_dataset(self.archive)
            with patch.object(data, "DATASET_SHA256", hashlib.sha256(original).hexdigest()):
                self.assertEqual(data.download_dataset(self.archive), self.archive)
                self.assertEqual(len(data.load_recordings(self.archive)), 1)
        self.assertEqual(self.archive.read_bytes(), original)

    def test_download_hash_failure_and_size_limit_leave_no_partial_file(self):
        for declared_size, expected in ((None, "SHA-256 mismatch"), (str(data.MAX_ARCHIVE_BYTES + 1), "size limit")):
            with self.subTest(declared_size=declared_size):
                response = io.BytesIO(b"not the pinned archive")
                response.headers = {} if declared_size is None else {"Content-Length": declared_size}
                with patch.object(data, "urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, expected):
                        data.download_dataset(self.archive)
                self.assertEqual(list(Path(self.temporary.name).iterdir()), [])

    def test_manifest_is_json_safe_and_preserves_source_hash_gaps_and_missingness(self):
        self.one_recording([self.row(), self.row("2020-02-08 13:30:49", Pressure="", anomaly="1")])
        result = data.manifest(self.archive, self.load())
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["recording_count"], 1)
        self.assertEqual(result["total_rows"], 2)
        self.assertEqual(result["archive_sha256"], hashlib.sha256(self.archive.read_bytes()).hexdigest())
        self.assertFalse(result["matches_pinned_archive"])
        recording = result["recordings"][0]
        self.assertEqual(recording["intervals_longer_than_one_second"], 1)
        self.assertEqual(recording["missing_sensor_values"]["Pressure"], 1)
        self.assertEqual(recording["anomaly_rows"], 1)
        self.assertEqual(recording["max_interval_s"], 2.0)


if __name__ == "__main__":
    unittest.main()
