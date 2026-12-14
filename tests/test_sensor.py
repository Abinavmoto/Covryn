"""Public contracts for timestamped scalar estimation and opt-in reacquisition."""

from dataclasses import FrozenInstanceError, asdict
import json
import math
import unittest

import numpy as np
from filterpy.kalman import KalmanFilter as ReferenceFilter
from numpy.testing import assert_allclose

from filterpy_rust import ReacquisitionPolicy, ScalarSensorFilter


def make_policy(**overrides):
    values = dict(min_rejections=3, min_duration_s=2.0, max_gap_s=1.0,
                  max_measurement_span=0.5)
    values.update(overrides)
    return ReacquisitionPolicy(**values)


def make_sensor(**overrides):
    values = dict(process_variance_rate=0.0, measurement_variance=1.0,
                  stale_after_s=2.0, max_mahalanobis_squared=9.0)
    values.update(overrides)
    return ScalarSensorFilter(**values)


def started_sensor(**overrides):
    """Establish both an initialization and an ordinary accepted correction."""
    sensor = make_sensor(**overrides)
    sensor.observe(0.0, 0.0)
    sensor.observe(1.0, 0.0)
    return sensor


class ScalarSensorTests(unittest.TestCase):
    def test_missing_prefix_and_single_use_initialization(self):
        sensor = make_sensor(process_variance_rate=0.5, measurement_variance=4.0)
        self.assertEqual(sensor.health_at(0.0).freshness, "unobserved")
        for timestamp in (0.0, 2.0):
            row = sensor.observe(timestamp, None)
            self.assertEqual(row.update_status, "missing")
            self.assertIsNone(row.estimate)
            self.assertIsNone(row.variance)
            self.assertIsNone(row.mahalanobis_squared)
            self.assertIsNone(row.estimate_age_before_update_s)
            self.assertEqual(row.health.freshness, "unobserved")
            self.assertIsNone(row.health.observation_age_s)
            self.assertIsNone(row.health.estimate_age_s)
            self.assertIsNone(row.health.accepted_update_age_s)

        initialized = sensor.observe(5.0, 10.0)
        self.assertEqual(initialized.update_status, "initialized")
        self.assertEqual(initialized.estimate, 10.0)
        # Consuming the initializing measurement again would halve this R.
        self.assertEqual(initialized.variance, 4.0)
        self.assertIsNone(initialized.mahalanobis_squared)
        self.assertEqual(initialized.health.estimate_age_s, 0.0)
        self.assertEqual(initialized.health.observation_age_s, 0.0)
        self.assertIsNone(initialized.health.accepted_update_age_s)

        missing = sensor.observe(7.0, None)
        self.assertEqual(missing.estimate, 10.0)
        self.assertAlmostEqual(missing.variance, 5.0)
        self.assertEqual(missing.health.freshness, "stale")
        self.assertEqual(missing.health.estimate_age_s, 2.0)
        self.assertEqual(missing.health.observation_age_s, 2.0)
        self.assertIsNone(missing.health.accepted_update_age_s)
        self.assertEqual(missing.health.rejections_since_acceptance, 0)

    def test_irregular_time_and_gate_match_independent_filterpy(self):
        samples = [(0.0, None), (0.5, None), (1.0, 2.0), (1.25, 2.5),
                   (2.75, None), (3.0, 50.0), (3.4, 2.25), (8.0, None), (9.0, -3.0)]
        rate, variance = 0.2, 1.5
        for gate in (None, 9.0):
            with self.subTest(gate=gate):
                sensor = make_sensor(process_variance_rate=rate,
                                     measurement_variance=variance,
                                     max_mahalanobis_squared=gate)
                reference, previous = None, None
                for timestamp, measurement in samples:
                    row = sensor.observe(timestamp, measurement)
                    expected_nis = None
                    if reference is None:
                        if measurement is None:
                            self.assertIsNone(row.estimate)
                            self.assertIsNone(row.variance)
                            self.assertEqual(row.update_status, "missing")
                            previous = timestamp
                            continue
                        reference = ReferenceFilter(dim_x=1, dim_z=1)
                        reference.x = np.array([measurement])
                        reference.P = np.array([[variance]])
                        reference.F = reference.H = np.ones((1, 1))
                        reference.R = np.array([[variance]])
                        expected_status = "initialized"
                    else:
                        reference.Q = np.array([[rate * (timestamp - previous)]])
                        reference.predict()
                        if measurement is None:
                            reference.update(None)
                            expected_status = "missing"
                        else:
                            residual = measurement - float(reference.x[0])
                            expected_nis = residual**2 / (float(reference.P[0, 0]) + variance)
                            if gate is not None and expected_nis > gate:
                                expected_status = "rejected"
                            else:
                                reference.update(np.array([measurement]))
                                expected_status = "accepted"
                    self.assertEqual(row.update_status, expected_status)
                    self.assertEqual(row.recovery_action, "none")
                    assert_allclose(row.estimate, reference.x[0], rtol=1e-12, atol=1e-12)
                    assert_allclose(row.variance, reference.P[0, 0], rtol=1e-12, atol=1e-12)
                    if expected_nis is None:
                        self.assertIsNone(row.mahalanobis_squared)
                    else:
                        assert_allclose(row.mahalanobis_squared, expected_nis,
                                        rtol=1e-12, atol=1e-12)
                    previous = timestamp

    def test_single_spike_is_rejected_without_reinitialization(self):
        sensor = started_sensor(recovery=make_policy())
        spike = sensor.observe(2.0, 10.0)
        self.assertEqual(spike.update_status, "rejected")
        self.assertEqual(spike.recovery_action, "none")
        self.assertIsNone(spike.recovery_reason)
        self.assertEqual(spike.recovery_rejections, 0)
        self.assertAlmostEqual(spike.mahalanobis_squared, 100.0 / 1.5)
        self.assertEqual(spike.estimate, 0.0)
        self.assertEqual(spike.health.observation_age_s, 0.0)
        self.assertEqual(spike.health.accepted_update_age_s, 1.0)
        self.assertEqual(spike.health.estimate_age_s, 1.0)
        self.assertEqual(spike.health.rejections_since_acceptance, 1)

        normal = sensor.observe(3.0, 0.0)
        self.assertEqual(normal.update_status, "accepted")
        self.assertEqual(normal.estimate, 0.0)
        self.assertEqual(normal.health.rejections_since_acceptance, 0)
        self.assertEqual(normal.health.recovery_count, 0)
        self.assertEqual(normal.health.estimate_age_s, 0.0)

    def test_sustained_change_retains_gate_evidence_and_distinct_ages(self):
        sensor = started_sensor(recovery=make_policy())
        first = sensor.observe(2.0, 10.0)
        second = sensor.observe(3.0, 10.1)
        self.assertEqual(first.recovery_action, "none")
        self.assertEqual(second.recovery_action, "none")
        self.assertEqual(second.health.freshness, "stale")

        recovered = sensor.observe(4.0, 9.9)
        self.assertEqual(recovered.update_status, "rejected")
        self.assertAlmostEqual(recovered.mahalanobis_squared, 9.9**2 / 1.5)
        self.assertEqual(recovered.recovery_action, "reinitialized")
        self.assertEqual(recovered.recovery_reason, "consistent_rejections")
        self.assertEqual(recovered.recovery_rejections, 3)
        self.assertEqual(recovered.estimate, 9.9)
        self.assertEqual(recovered.variance, 1.0)
        self.assertEqual(recovered.estimate_age_before_update_s, 3.0)
        self.assertEqual(recovered.health.observation_age_s, 0.0)
        self.assertEqual(recovered.health.accepted_update_age_s, 3.0)
        self.assertEqual(recovered.health.estimate_age_s, 0.0)
        self.assertEqual(recovered.health.freshness, "fresh")
        self.assertEqual(recovered.health.rejections_since_acceptance, 3)
        self.assertEqual(recovered.health.recovery_count, 1)

        accepted = sensor.observe(5.0, 9.9)
        self.assertEqual(accepted.update_status, "accepted")
        self.assertAlmostEqual(accepted.variance, 0.5)
        self.assertEqual(accepted.health.accepted_update_age_s, 0.0)
        self.assertEqual(accepted.health.rejections_since_acceptance, 0)
        self.assertEqual(accepted.health.recovery_count, 1)
        # Later state changes cannot rewrite the recorded recovery event.
        self.assertEqual(recovered.health.accepted_update_age_s, 3.0)
        self.assertEqual(recovered.health.rejections_since_acceptance, 3)

    def test_recovery_remains_disabled_when_only_gating_is_configured(self):
        sensor = started_sensor()
        for timestamp in range(2, 22):
            row = sensor.observe(float(timestamp), 100.0)
            self.assertEqual(row.update_status, "rejected")
            self.assertEqual(row.recovery_action, "none")
            self.assertEqual(row.estimate, 0.0)
            self.assertEqual(row.health.recovery_count, 0)
        self.assertEqual(row.health.freshness, "stale")
        self.assertEqual(row.health.estimate_age_s, 20.0)
        self.assertEqual(row.health.rejections_since_acceptance, 20)

    def test_missing_breaks_confirmation_without_erasing_rejection_history(self):
        sensor = started_sensor(recovery=make_policy())
        sensor.observe(2.0, 10.0)
        missing = sensor.observe(3.0, None)
        self.assertEqual(missing.update_status, "missing")
        self.assertEqual(missing.recovery_action, "none")
        self.assertEqual(missing.health.rejections_since_acceptance, 1)
        self.assertEqual(missing.health.observation_age_s, 1.0)
        self.assertEqual(missing.health.estimate_age_s, 2.0)
        for timestamp in (4.0, 5.0):
            self.assertEqual(sensor.observe(timestamp, 10.0).recovery_action, "none")
        recovered = sensor.observe(6.0, 10.0)
        self.assertEqual(recovered.recovery_action, "reinitialized")
        self.assertEqual(recovered.recovery_rejections, 3)
        self.assertEqual(recovered.health.rejections_since_acceptance, 4)

    def test_accepted_update_breaks_confirmation_and_clears_rejection_history(self):
        sensor = started_sensor(recovery=make_policy())
        sensor.observe(2.0, 10.0)
        sensor.observe(3.0, 10.0)
        accepted = sensor.observe(4.0, 0.0)
        self.assertEqual(accepted.update_status, "accepted")
        self.assertEqual(accepted.health.rejections_since_acceptance, 0)
        for timestamp in (5.0, 6.0):
            self.assertEqual(sensor.observe(timestamp, 10.0).recovery_action, "none")
        recovered = sensor.observe(7.0, 10.0)
        self.assertEqual(recovered.recovery_action, "reinitialized")
        self.assertEqual(recovered.recovery_rejections, 3)
        self.assertEqual(recovered.health.rejections_since_acceptance, 3)

    def test_long_gap_restarts_confirmation_even_without_a_missing_event(self):
        sensor = started_sensor(recovery=make_policy())
        for timestamp in (2.0, 3.0, 5.0, 6.0):
            row = sensor.observe(timestamp, 10.0)
            self.assertEqual(row.recovery_action, "none")
        recovered = sensor.observe(7.0, 10.0)
        self.assertEqual(recovered.recovery_action, "reinitialized")
        self.assertEqual(recovered.recovery_rejections, 3)
        self.assertEqual(recovered.health.rejections_since_acceptance, 5)

    def test_sign_and_cumulative_span_changes_restart_confirmation(self):
        cases = {
            "sign": ([10.0, -10.0, -10.0, -10.0], 5.0),
            "span": ([10.0, 12.0, 12.1, 12.2], 5.0),
            # Adjacent differences fit; the whole candidate window does not.
            "cumulative_span": ([10.0, 10.4, 10.8, 10.8, 10.8], 6.0),
        }
        for name, (measurements, recovery_time) in cases.items():
            with self.subTest(case=name):
                sensor = started_sensor(recovery=make_policy())
                for timestamp, measurement in enumerate(measurements, start=2):
                    row = sensor.observe(float(timestamp), measurement)
                    self.assertEqual(row.update_status, "rejected")
                    self.assertEqual(row.recovery_action,
                                     "reinitialized" if timestamp == recovery_time else "none")
                self.assertEqual(row.recovery_rejections, 3)

    def test_recovery_requires_both_count_and_duration_and_includes_boundaries(self):
        cases = [
            (make_policy(min_rejections=4, min_duration_s=1.0), [10.0] * 4),
            (make_policy(min_rejections=3, min_duration_s=3.0), [10.0] * 4),
            (make_policy(), [10.0, 10.25, 10.5]),
        ]
        for policy, measurements in cases:
            with self.subTest(policy=policy):
                sensor = started_sensor(recovery=policy)
                for index, measurement in enumerate(measurements):
                    row = sensor.observe(2.0 + index, measurement)
                    self.assertEqual(row.recovery_action,
                                     "reinitialized" if index == len(measurements) - 1 else "none")
                self.assertEqual(row.recovery_rejections, len(measurements))

    def test_health_queries_are_nonmutating_and_have_an_exact_stale_boundary(self):
        sensor, control = started_sensor(), started_sensor()
        self.assertEqual(sensor.health_at(1.0).freshness, "fresh")
        self.assertEqual(sensor.health_at(math.nextafter(3.0, 0.0)).freshness, "fresh")
        boundary = sensor.health_at(3.0)
        self.assertEqual(boundary.freshness, "stale")
        self.assertEqual(boundary.estimate_age_s, 2.0)
        future = sensor.health_at(1000.0)
        self.assertEqual(future.observation_age_s, 999.0)
        self.assertEqual(sensor.health_at(1.0), control.health_at(1.0))
        for timestamp in (0.0, float("nan"), float("inf"), -float("inf")):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                sensor.health_at(timestamp)
        # A read-only future query must not advance the event clock.
        self.assertEqual(sensor.observe(2.0, 0.25), control.observe(2.0, 0.25))

    def test_invalid_inputs_leave_state_time_and_confirmation_unchanged(self):
        invalid = [(2.0, 10.0), (1.5, 10.0), (float("nan"), 10.0),
                   (float("inf"), 10.0), (-float("inf"), 10.0),
                   (3.0, float("nan")), (3.0, float("inf")), (3.0, -float("inf"))]
        for timestamp, measurement in invalid:
            with self.subTest(timestamp=timestamp, measurement=measurement):
                sensor = started_sensor(process_variance_rate=0.25, recovery=make_policy())
                control = started_sensor(process_variance_rate=0.25, recovery=make_policy())
                sensor.observe(2.0, 10.0)
                control.observe(2.0, 10.0)
                before = sensor.health_at(2.0)
                with self.assertRaises(ValueError):
                    sensor.observe(timestamp, measurement)
                self.assertEqual(sensor.health_at(2.0), before)
                for next_time in (3.0, 4.0):
                    self.assertEqual(sensor.observe(next_time, 10.0),
                                     control.observe(next_time, 10.0))

    def test_numerical_failures_allow_a_correct_retry(self):
        cases = [
            ({"process_variance_rate": 1e308}, 0.0, 2.0, None, 1e-308, None),
            ({"process_variance_rate": 0.0}, -1e308, 1e308, None,
             math.nextafter(-1e308, math.inf), None),
            ({"process_variance_rate": 0.25}, 0.0, 1.0, 1e308, 1.0, 0.0),
        ]
        for settings, first_time, bad_time, bad_value, retry_time, retry_value in cases:
            with self.subTest(settings=settings, bad_time=bad_time, bad_value=bad_value):
                sensor, control = make_sensor(**settings), make_sensor(**settings)
                sensor.observe(first_time, 0.0)
                control.observe(first_time, 0.0)
                before = sensor.health_at(first_time)
                with self.assertRaises(ValueError):
                    sensor.observe(bad_time, bad_value)
                self.assertEqual(sensor.health_at(first_time), before)
                self.assertEqual(sensor.observe(retry_time, retry_value),
                                 control.observe(retry_time, retry_value))

    def test_overflowing_health_query_does_not_advance_the_stream(self):
        sensor, control = make_sensor(), make_sensor()
        sensor.observe(-1e308, 0.0)
        control.observe(-1e308, 0.0)
        with self.assertRaises(ValueError):
            sensor.health_at(1e308)
        retry_time = math.nextafter(-1e308, math.inf)
        self.assertEqual(sensor.observe(retry_time, None), control.observe(retry_time, None))

    def test_configuration_rejects_nonfinite_or_invalid_limits(self):
        invalid = {
            "process_variance_rate": [-1.0, float("nan"), float("inf")],
            "measurement_variance": [0.0, -1.0, float("nan"), float("inf")],
            "stale_after_s": [0.0, -1.0, float("nan"), float("inf")],
            "max_mahalanobis_squared": [-1.0, float("nan"), float("inf")],
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    make_sensor(**{name: value})
        with self.assertRaises(ValueError):
            make_sensor(max_mahalanobis_squared=None, recovery=make_policy())

        invalid_policy = {
            "min_rejections": [True, False, 0, 1, -1, 2.5],
            "min_duration_s": [0.0, -1.0, float("nan"), float("inf")],
            "max_gap_s": [0.0, -1.0, float("nan"), float("inf")],
            "max_measurement_span": [0.0, -1.0, float("nan"), float("inf")],
        }
        for name, values in invalid_policy.items():
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaises((TypeError, ValueError, OverflowError)):
                        make_sensor(recovery=make_policy(**{name: value}))

    def test_audit_records_and_policy_are_immutable_and_json_serializable(self):
        policy = make_policy()
        sensor = started_sensor(recovery=policy)
        rows = [sensor.observe(t, z) for t, z in
                [(2.0, None), (3.0, 10.0), (4.0, 10.0), (5.0, 10.0)]]
        records = [asdict(row) for row in rows]
        self.assertEqual(json.loads(json.dumps(records, allow_nan=False)), records)
        recovered = rows[-1]
        self.assertEqual(recovered.recovery_action, "reinitialized")
        for obj, name, value in ((policy, "min_rejections", 2),
                                 (recovered, "update_status", "accepted"),
                                 (recovered.health, "accepted_update_age_s", 0.0)):
            with self.subTest(field=name), self.assertRaises(FrozenInstanceError):
                setattr(obj, name, value)


if __name__ == "__main__":
    unittest.main()
