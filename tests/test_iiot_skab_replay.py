"""Causality, uncertainty and scoring-isolation contracts for SKAB replay."""

from dataclasses import replace
import unittest

import numpy as np

from benchmarks import iiot_skab as replay_module
from benchmarks.iiot_skab_data import CHANNEL_UNITS, Recording


class SkabReplayTests(unittest.TestCase):
    def setUp(self):
        self.settings = replay_module.Settings(
            measurement_variance=4.0,
            process_variance_per_s=0.5,
            ema_time_constant_s=2.0,
            gate_nis_threshold=9.0,
        )

    def assert_same_outputs(self, actual, expected, *, include_nis=True):
        keys = ["forecast", "estimate", "variance", "accepted_age_s", "status"]
        if include_nis:
            keys.append("nis")
        for key in keys:
            with self.subTest(output=key):
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12, equal_nan=True)

    @staticmethod
    def recording(name, timestamps, measurements, *, start="2020-02-08 13:30:47", label=0):
        values = {channel: np.asarray(measurements, dtype=np.float64).copy() + i
                  for i, channel in enumerate(CHANNEL_UNITS)}
        size = len(timestamps)
        return Recording(name, np.asarray(timestamps, dtype=np.float64), values,
                         np.full(size, label, dtype=np.uint8),
                         np.full(size, label, dtype=np.uint8), start)

    def test_forecasts_precede_updates_and_do_not_use_future_measurements(self):
        config = replace(self.settings, process_variance_per_s=0.0)
        result = replay_module.replay([0.0, 1.0], [10.0, 14.0], config)
        self.assertTrue(np.isnan(result["forecast"][0]))
        self.assertEqual(result["forecast"][1], 10.0)
        self.assertAlmostEqual(result["estimate"][1], 12.0)
        self.assertAlmostEqual(result["variance"][1], 2.0)
        for method in replay_module.METHODS:
            with self.subTest(method=method):
                original = replay_module.replay([0, 1, 2, 4], [10, 12, 14, 10], self.settings, method)
                changed = replay_module.replay([0, 1, 2, 4], [10, 12, -100, 999], self.settings, method)
                np.testing.assert_array_equal(original["forecast"][:3], changed["forecast"][:3])
                np.testing.assert_array_equal(original["estimate"][:2], changed["estimate"][:2])

    def test_missing_prefix_stays_unavailable_and_first_observation_is_consumed_once(self):
        timestamps = [0, 1, 3, 5, 8]
        values = [np.nan, np.nan, 10.0, np.nan, 14.0]
        for method in replay_module.METHODS:
            with self.subTest(method=method):
                output = replay_module.replay(timestamps, values, self.settings, method)
                np.testing.assert_array_equal(output["status"], [0, 0, 3, 0, 1])
                self.assertTrue(np.isnan(output["estimate"][:2]).all())
                self.assertTrue(np.isnan(output["forecast"][:3]).all())
                self.assertEqual(output["estimate"][2], 10.0)
                self.assertEqual(output["accepted_age_s"][2], 0.0)
                self.assertEqual(output["accepted_age_s"][3], 2.0)
                if method in ("kalman", "gated_kalman"):
                    self.assertEqual(output["variance"][2], 4.0)
                    self.assertEqual(output["variance"][3], 5.0)
                    self.assertTrue(np.isnan(output["nis"][2]))

    def test_gaps_and_rejection_propagate_uncertainty_without_inventing_corrections(self):
        for method in ("kalman", "gated_kalman"):
            with self.subTest(method=method):
                output = replay_module.replay([0, 1, 4, 10], [5, np.nan, np.nan, np.nan], self.settings, method)
                np.testing.assert_allclose(output["variance"], [4.0, 4.5, 6.0, 9.0])
                np.testing.assert_array_equal(output["estimate"], [5, 5, 5, 5])
                np.testing.assert_array_equal(output["accepted_age_s"], [0, 1, 4, 10])
                np.testing.assert_array_equal(output["status"], [3, 0, 0, 0])
        rejected = replay_module.replay([0, 2, 5], [10, 1000, np.nan], self.settings, "gated_kalman")
        np.testing.assert_array_equal(rejected["status"], [3, 2, 0])
        np.testing.assert_array_equal(rejected["estimate"], [10, 10, 10])
        np.testing.assert_allclose(rejected["variance"], [4.0, 5.0, 6.5])
        np.testing.assert_array_equal(rejected["accepted_age_s"], [0, 2, 5])
        self.assertAlmostEqual(rejected["nis"][1], 990.0 ** 2 / 9.0)

    def test_cached_models_preserve_all_replay_outputs(self):
        timestamps = [0, 1, 2, 4, 6, 8, 9]
        values = [1, 1.1, np.nan, 5, 5.2, np.nan, 1.4]
        for method in ("kalman", "gated_kalman"):
            with self.subTest(method=method):
                cached = replay_module.replay(timestamps, values, self.settings, method, reuse_model=True)
                uncached = replay_module.replay(timestamps, values, self.settings, method, reuse_model=False)
                self.assert_same_outputs(cached, uncached)
                self.assertEqual(cached["model_updates"], 3)
                self.assertEqual(uncached["model_updates"], 6)

    def test_rust_filterpy_state_covariance_and_forecast_parity(self):
        timestamps = [0.0, 0.25, 1.5, 2.0, 5.0, 11.0]
        cases = ([10, 11, 9, 12, 13, 14],
                 [np.nan, 10, np.nan, 12, np.nan, 14],
                 [np.nan] * len(timestamps))
        for values in cases:
            with self.subTest(values=values):
                rust = replay_module.replay(timestamps, values, self.settings, engine="rust")
                reference = replay_module.replay(timestamps, values, self.settings, engine="filterpy")
                self.assert_same_outputs(rust, reference, include_nis=False)

    def test_invalid_settings_and_stream_contracts_fail(self):
        invalid_settings = [replace(self.settings, **{key: value}) for key, value in (
            ("measurement_variance", 0), ("measurement_variance", -1),
            ("process_variance_per_s", -1), ("ema_time_constant_s", 0),
            ("gate_nis_threshold", -1), ("measurement_variance", np.nan),
            ("process_variance_per_s", np.inf), ("ema_time_constant_s", np.nan),
            ("gate_nis_threshold", np.inf),
        )]
        for settings in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    replay_module.replay([0, 1], [1, 2], settings)
        for timestamps, values in (([], []), ([0, 1], [1]), ([[0, 1]], [[1, 2]]),
                                   ([0, 0], [1, 2]), ([1, 0], [1, 2]),
                                   ([0, np.nan], [1, 2]), ([0, np.inf], [1, 2]),
                                   ([0, 1], [1, np.inf])):
            with self.subTest(timestamps=timestamps, values=values):
                with self.assertRaises(ValueError):
                    replay_module.replay(timestamps, values, self.settings)
        for kwargs in ({"method": "unknown"}, {"engine": "unknown"},
                       {"method": "gated_kalman", "engine": "filterpy"}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    replay_module.replay([0, 1], [1, 2], self.settings, **kwargs)

    def test_labels_reference_and_other_recordings_cannot_change_a_replay(self):
        first = self.recording("first", [0, 1, 3], [1, 2, 3])
        relabeled = replace(first, anomaly=np.ones(3, dtype=np.uint8), changepoint=np.ones(3, dtype=np.uint8))
        other = self.recording("other", [0, 2, 8], [500, 50, 700])
        for method in replay_module.METHODS:
            with self.subTest(method=method):
                baseline = replay_module.replay(first.timestamps, first.values["Pressure"], self.settings, method)
                replay_module.replay(other.timestamps, other.values["Pressure"], self.settings, method)
                after_other = replay_module.replay(first.timestamps, first.values["Pressure"], self.settings, method)
                changed_labels = replay_module.replay(relabeled.timestamps, relabeled.values["Pressure"], self.settings, method)
                self.assert_same_outputs(after_other, baseline)
                self.assert_same_outputs(changed_labels, baseline)
        for forbidden in ("reference", "labels"):
            with self.subTest(forbidden=forbidden):
                with self.assertRaises(TypeError):
                    replay_module.replay(first.timestamps, first.values["Pressure"], self.settings,
                                         **{forbidden: np.full(3, 9999.0)})

    def test_canonical_masks_are_order_independent_and_use_clock_plus_all_sensors(self):
        first = self.recording("a", [0, 1, 3], [10, 11, 13])
        copied = replace(first, name="b", anomaly=np.ones(3, dtype=np.uint8))
        shifted = self.recording("z", [0, 1, 2], [11, 12, 13], start="2020-02-08 13:30:48")
        # Equal missing cells describe the same recorded row, despite NaN != NaN.
        first.values["Temperature"][1] = np.nan
        shifted.values["Temperature"][0] = np.nan
        # Last point shares time and seven channels but is a different observation.
        shifted.values["Voltage"][-1] += 1.0
        expected_masks = {"a": [True, True, True], "b": [False, False, False],
                          "z": [False, True, True]}
        for order in ([shifted, copied, first], [first, copied, shifted]):
            masks, counts = replay_module.canonical_masks(order)
            self.assertEqual(counts, {"a": 0, "b": 3, "z": 1})
            for name, expected in expected_masks.items():
                np.testing.assert_array_equal(masks[name], expected)

    def test_conflicting_labels_are_excluded_from_label_metrics_only(self):
        first = self.recording("a", [0, 1, 2, 3], [10, 10, 1000, 11])
        first = replace(first, anomaly=np.array([0, 0, 0, 1], dtype=np.uint8))
        other = replace(first, name="b", anomaly=np.array([0, 0, 1, 1], dtype=np.uint8),
                        changepoint=np.array([0, 1, 0, 0], dtype=np.uint8))
        unlabeled = replace(first, name="normal", anomaly=None, changepoint=None)
        keys = list(replay_module.fingerprint_keys(first))
        expected_conflicts = {keys[1], keys[2]}
        for order in ([first, other, unlabeled], [unlabeled, other, first]):
            self.assertEqual(replay_module.ambiguous_label_keys(order), expected_conflicts)
        label_mask = np.array([key not in expected_conflicts for key in keys], dtype=bool)
        output = replay_module.replay(first.timestamps, first.values["Pressure"],
                                      self.settings, "gated_kalman")
        original = replay_module.stats(first, "Pressure", output, 0.0)
        filtered = replay_module.stats(first, "Pressure", output, 0.0, label_mask=label_mask)
        for metric in ("scored_count", "forecast_squared_error_sum", "forecast_absolute_error_sum",
                       "forecast_rmse", "forecast_mae"):
            self.assertEqual(original[metric], filtered[metric])
        self.assertEqual(filtered["scored_count"], 3)
        self.assertEqual(original["normal_rejected_count"], 1)
        self.assertEqual(filtered["normal_rejected_count"], 0)
        self.assertEqual(filtered["normal_scored_count"], 0)
        self.assertEqual(filtered["anomaly_scored_count"], 1)
        self.assertEqual(filtered["ambiguous_label_scored_count"], 2)


if __name__ == "__main__":
    unittest.main()
