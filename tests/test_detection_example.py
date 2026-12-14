"""Integration checks for numeric detection replay, without video dependencies."""

import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples import detection_stream as example


class DetectionReplayTests(unittest.TestCase):
    def test_synthetic_stream_preserves_missing_and_rejected_measurements(self):
        observations = example.make_synthetic_stream()
        rows, summary = example.replay(observations)
        self.assertEqual(len(rows), len(observations))
        self.assertEqual(rows[0]["status"], "initialized")
        displaced = len(observations) // 2
        self.assertEqual(rows[displaced]["status"], "rejected")
        self.assertEqual(rows[displaced]["x_px"], observations[displaced].x_px)
        self.assertGreater(rows[displaced]["mahalanobis_squared"], example.DEFAULT_GATE)
        self.assertEqual(summary["status_counts"]["missing"], 4)
        self.assertEqual(summary["reference_metrics"]["missing_reference_samples"], 4)
        metrics = summary["reference_metrics"]
        self.assertLess(
            metrics["filtered_position_rmse_px_on_observed_samples"],
            metrics["raw_position_rmse_px_on_observed_samples"],
        )
        for row in rows:
            if row["status"] == "missing":
                self.assertIsNone(row["x_px"])
                self.assertIsNone(row["y_px"])
                self.assertIsNone(row["mahalanobis_squared"])
            self.assertTrue(np.isfinite(row["estimated_x_px"]))
            self.assertTrue(np.isfinite(row["estimated_y_px"]))
            self.assertGreaterEqual(row["variance_x_px2"], 0.0)
            self.assertGreaterEqual(row["variance_y_px2"], 0.0)

    def test_references_do_not_affect_filter_states(self):
        observations = example.make_synthetic_stream(steps=30)
        changed = [
            replace(row, reference_x_px=-5000.0, reference_y_px=20000.0)
            for row in observations
        ]
        original_rows, _ = example.replay(observations)
        changed_rows, _ = example.replay(changed)
        for left, right in zip(original_rows, changed_rows):
            for key in (
                "estimated_x_px", "estimated_y_px", "velocity_x_px_s", "velocity_y_px_s",
                "status", "mahalanobis_squared",
            ):
                self.assertEqual(left[key], right[key])

    def test_gating_is_optional_and_missing_predictions_continue(self):
        observations = example.make_synthetic_stream(steps=30)
        rows, summary = example.replay(
            observations, example.ReplayConfig(max_mahalanobis_squared=None)
        )
        self.assertEqual(summary["status_counts"]["rejected"], 0)
        self.assertEqual(rows[len(observations) // 2]["status"], "accepted")
        first_missing = len(observations) // 3
        self.assertNotEqual(
            rows[first_missing]["estimated_x_px"], rows[first_missing - 1]["estimated_x_px"]
        )
        self.assertGreater(
            rows[first_missing]["variance_x_px2"], rows[first_missing - 1]["variance_x_px2"]
        )

    def test_irregular_missing_intervals_use_full_elapsed_time(self):
        observations = [
            example.Observation(0.0, 20.0, 30.0),
            example.Observation(0.1, None, None),
            example.Observation(0.5, None, None),
        ]
        config = example.ReplayConfig()
        rows, _ = example.replay(observations, config)
        # With no corrections, composing 0.1 s and 0.4 s predictions must
        # equal the continuous-noise propagation across the full half second.
        expected_variance = (
            config.measurement_std_px**2
            + config.initial_velocity_std_px_s**2 * 0.5**2
            + config.acceleration_spectral_density * 0.5**3 / 3.0
        )
        self.assertAlmostEqual(rows[-1]["variance_x_px2"], expected_variance)
        self.assertAlmostEqual(rows[-1]["variance_y_px2"], expected_variance)

    def test_bad_time_order_fails_before_filter_construction(self):
        for last_time in (1.0, 0.5, np.inf):
            observations = [
                example.Observation(0.0, 0.0, 0.0),
                example.Observation(1.0, 1.0, 1.0),
                example.Observation(last_time, 2.0, 2.0),
            ]
            with self.subTest(last_time=last_time):
                with patch.object(example, "StreamingKalmanFilter") as constructor:
                    with self.assertRaises(ValueError):
                        example.replay(observations)
                    constructor.assert_not_called()

    def test_csv_zero_missing_and_reference_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            path.write_text(
                "timestamp_s,x_px,y_px,reference_x_px,reference_y_px\n"
                "0,0,0,0,0\n"
                "0.1,,,0.1,0.2\n"
                "0.3,0.3,0.6,,\n", encoding="utf-8"
            )
            observations = example.read_observations(path)
        self.assertEqual((observations[0].x_px, observations[0].y_px), (0.0, 0.0))
        self.assertIsNone(observations[1].x_px)
        self.assertIsNone(observations[2].reference_x_px)
        _, summary = example.replay(observations)
        self.assertEqual(summary["reference_metrics"]["observed_reference_samples"], 1)
        self.assertEqual(summary["reference_metrics"]["missing_reference_samples"], 1)

    def test_invalid_csv_does_not_silently_impute_coordinates(self):
        invalid = [
            "timestamp_s,x_px,y_px\n0,1,\n",
            "timestamp_s,x_px,y_px\n0,nan,2\n",
            "timestamp_s,x_px,y_px\n0,,\n",
            "timestamp_s,x_px,y_px\n0,1,2\n0,3,4\n",
            "timestamp_s,x_px,y_px,reference_x_px\n0,1,2,1\n",
            "timestamp_s,x_px,x_px,y_px\n0,1,1,2\n",
            "timestamp_s,x_px,y_px\n",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.csv"
            for content in invalid:
                with self.subTest(content=content):
                    path.write_text(content, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        example.read_observations(path)

    def test_cli_output_can_be_replayed_without_reference_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(example.main(["--output-dir", directory]), 0)
            summary = json.loads(captured.getvalue())
            output = Path(directory)
            self.assertEqual(json.loads((output / "detection_stream.json").read_text()), summary)
            observations = example.read_observations(output / "detection_stream.csv")
            _, repeated = example.replay(observations)
            self.assertEqual(repeated["status_counts"], summary["status_counts"])
            self.assertEqual(repeated["reference_metrics"], summary["reference_metrics"])


if __name__ == "__main__":
    unittest.main()
