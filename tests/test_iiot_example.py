"""Application contracts for timestamped sensor estimation."""

import unittest

import numpy as np

from examples import iiot_sensor_stream as example


class PressureEstimatorTests(unittest.TestCase):
    def test_invalid_timestamp_or_measurement_does_not_mutate_state(self):
        estimator = example.PressureEstimator(example.Settings(), gated=True)
        estimator.observe(1.0, 50.0)
        initial_x = estimator.filter.x.copy()
        initial_p = estimator.filter.P.copy()
        initial_q = estimator.filter.Q.copy()
        initial_times = (estimator.last_timestamp_s,
                         estimator.last_observed_timestamp_s,
                         estimator.last_accepted_timestamp_s)
        invalid = [(1.0, 55.0), (0.5, 55.0), (np.nan, 55.0),
                   (np.inf, 55.0), (2.0, np.nan), (2.0, np.inf)]
        for timestamp, measurement in invalid:
            with self.subTest(timestamp=timestamp, measurement=measurement):
                with self.assertRaises(ValueError):
                    estimator.observe(timestamp, measurement)
                np.testing.assert_array_equal(estimator.filter.x, initial_x)
                np.testing.assert_array_equal(estimator.filter.P, initial_p)
                np.testing.assert_array_equal(estimator.filter.Q, initial_q)
                self.assertEqual((estimator.last_timestamp_s,
                                  estimator.last_observed_timestamp_s,
                                  estimator.last_accepted_timestamp_s), initial_times)
                self.assertEqual(estimator.consecutive_rejections, 0)

    def test_missing_reading_propagates_uncertainty_without_correction(self):
        settings = example.Settings()
        estimator = example.PressureEstimator(settings, gated=True)
        initial = estimator.observe(0.0, 50.0)
        missing = estimator.observe(10.0, None)
        self.assertEqual(missing["status"], "missing")
        self.assertIsNone(missing["measurement_kpa"])
        self.assertIsNone(missing["mahalanobis_squared"])
        self.assertEqual(missing["estimate_kpa"], initial["estimate_kpa"])
        self.assertAlmostEqual(missing["variance_kpa2"], initial["variance_kpa2"]
                               + settings.process_variance_rate_kpa2_per_s * 10.0)
        self.assertEqual(missing["last_observation_age_s"], 10.0)
        self.assertEqual(missing["last_accepted_observation_age_s"], 10.0)

    def test_gate_can_reject_a_genuine_process_step(self):
        settings = example.Settings()
        plain = example.PressureEstimator(settings)
        gated = example.PressureEstimator(settings, gated=True)
        plain.observe(0.0, 50.0)
        before = gated.observe(0.0, 50.0)
        # This observation represents a genuine changed process in this test.
        # The innovation gate has no access to that interpretation.
        accepted = plain.observe(0.1, 55.0)
        rejected = gated.observe(0.1, 55.0)
        self.assertEqual(accepted["status"], "accepted")
        self.assertEqual(rejected["status"], "rejected")
        self.assertEqual(rejected["measurement_kpa"], 55.0)
        self.assertGreater(rejected["mahalanobis_squared"], settings.max_mahalanobis_squared)
        self.assertEqual(rejected["estimate_kpa"], before["estimate_kpa"])
        self.assertAlmostEqual(rejected["variance_kpa2"], before["variance_kpa2"]
                               + settings.process_variance_rate_kpa2_per_s * 0.1)
        self.assertLess(abs(accepted["estimate_kpa"] - 55.0),
                        abs(rejected["estimate_kpa"] - 55.0))
        self.assertEqual(rejected["last_observation_age_s"], 0.0)
        self.assertEqual(rejected["last_accepted_observation_age_s"], 0.1)
        self.assertEqual(rejected["consecutive_rejections"], 1)

    def test_reference_values_never_change_estimates(self):
        samples = [
            {"timestamp_s": 0.0, "measurement_kpa": 50.0, "reference_kpa": 50.0},
            {"timestamp_s": 0.1, "measurement_kpa": None, "reference_kpa": 50.0},
            {"timestamp_s": 0.3, "measurement_kpa": 50.2, "reference_kpa": 50.0},
        ]
        changed = [dict(sample, reference_kpa=1000.0) for sample in samples]
        original_rows = example.replay(samples, example.Settings())
        changed_rows = example.replay(changed, example.Settings())
        for original, altered in zip(original_rows, changed_rows):
            for key in original:
                if key != "reference_kpa":
                    self.assertEqual(original[key], altered[key])


if __name__ == "__main__":
    unittest.main()
