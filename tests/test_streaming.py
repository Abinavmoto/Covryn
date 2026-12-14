"""Independent numerical and ownership checks for the persistent API."""
import math
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from filterpy.common import Q_continuous_white_noise as reference_q
from filterpy.kalman import KalmanFilter as ReferenceFilter

from filterpy_rust import (
    Q_continuous_white_noise, StreamingKalmanFilter,
)


def make_filter(**overrides):
    model = dict(x=[2.0], P=[[3.0]], F=[[1.0]], Q=[[0.1]], H=[[1.0]], R=[[1.0]])
    model.update(overrides)
    return StreamingKalmanFilter(**model)


def assert_snapshot_equal(test, before, after):
    test.assertEqual(set(before), set(after))
    for key in before:
        if isinstance(before[key], np.ndarray):
            assert_array_equal(before[key], after[key], err_msg=key)
        else:
            test.assertEqual(before[key], after[key], key)


class StreamingTests(unittest.TestCase):
    def test_scalar_candidate_query_does_not_mutate_any_state(self):
        kf = make_filter()
        before = kf.snapshot()
        score = kf.innovation(4.0)
        assert_allclose(score.residual, [2.0])
        assert_allclose(score.covariance, [[4.0]])
        self.assertAlmostEqual(score.mahalanobis_squared, 1.0)
        self.assertAlmostEqual(score.log_likelihood, -0.5 * (math.log(2*math.pi) + math.log(4) + 1))
        assert_snapshot_equal(self, before, kf.snapshot())

    def test_correlated_candidate_uses_full_covariance(self):
        p = np.array([[4.0, 1.8], [1.8, 2.0]])
        r = np.array([[1.0, 0.2], [0.2, 0.5]])
        kf = make_filter(x=[1.0, -2.0], P=p, F=np.eye(2), Q=0.1, H=np.eye(2), R=r)
        z = np.array([4.0, 0.0])
        residual, s = z - kf.x, p + r
        score = kf.innovation(z)
        expected = residual @ np.linalg.solve(s, residual)
        self.assertAlmostEqual(score.mahalanobis_squared, expected, places=12)
        self.assertGreater(abs(expected - np.sum(residual**2 / np.diag(s))), 0.1)

    def test_irregular_model_changes_match_filterpy(self):
        rng = np.random.default_rng(20261214)
        kf = StreamingKalmanFilter(
            x=[0.0, 1.0], P=np.eye(2)*3, F=np.eye(2), Q=np.zeros((2, 2)),
            H=[[1.0, 0.0]], R=0.25,
        )
        ref = ReferenceFilter(dim_x=2, dim_z=1)
        ref.x = np.array([0.0, 1.0])
        ref.P = np.eye(2)*3
        time = 0.0
        for step in range(90):
            dt = rng.uniform(0.03, 0.4)
            time += dt
            f = np.array([[1.0, dt], [0.0, 1.0]])
            q = reference_q(2, dt=dt, spectral_density=0.07)
            h = np.array([[1.0, 0.1 if step % 5 == 0 else 0.0]])
            r = np.array([[0.25 if step % 7 else 0.4]])
            kf.set_process_model(f, q)
            kf.set_measurement_model(h, r)
            ref.F, ref.Q, ref.H, ref.R = f, q, h, r
            b = np.array([[0.5*dt*dt], [dt]])
            kf.predict(u=[0.05], B=b, alpha=1.002)
            ref.alpha = 1.002
            ref.predict(u=np.array([0.05]), B=b)
            assert_allclose(kf.x, ref.x, rtol=2e-10, atol=2e-11)
            assert_allclose(kf.P, ref.P, rtol=2e-10, atol=2e-11)
            z = None if step % 11 == 0 else np.array([time + rng.normal(0, 0.5)])
            if z is not None:
                candidate = kf.innovation(z)
                y = z - h @ ref.x
                s = h @ ref.P @ h.T + r
                assert_allclose(candidate.mahalanobis_squared, y @ np.linalg.solve(s, y),
                                rtol=2e-10, atol=2e-11)
            result = kf.update(z)
            ref.update(z)
            self.assertEqual(result.status, "missing" if z is None else "accepted")
            assert_allclose(kf.x, ref.x, rtol=2e-10, atol=2e-11)
            assert_allclose(kf.P, ref.P, rtol=2e-10, atol=2e-11)
            if z is not None:
                assert_allclose(result.mahalanobis_squared, ref.mahalanobis**2,
                                rtol=2e-10, atol=2e-11)
                self.assertAlmostEqual(kf.snapshot()["log_likelihood"], ref.log_likelihood, places=10)

    def test_rejected_update_preserves_all_state_and_returns_candidate_score(self):
        kf = make_filter()
        kf.update(2.1)
        kf.predict()
        before = kf.snapshot()
        result = kf.update(100.0, max_mahalanobis_squared=9.0)
        self.assertEqual(result.status, "rejected")
        self.assertGreater(result.mahalanobis_squared, 9.0)
        assert_snapshot_equal(self, before, kf.snapshot())
        # Gating is opt-in: the same surprising input is accepted by default.
        self.assertEqual(kf.update(100.0).status, "accepted")
        self.assertGreater(kf.x[0], before["x"][0])

    def test_gate_equality_is_accepted(self):
        kf = make_filter()
        result = kf.update(4.0, max_mahalanobis_squared=1.0)
        self.assertEqual(result.status, "accepted")
        self.assertAlmostEqual(kf.x[0], 3.5)

    def test_missing_is_distinct_and_invalid_gate_is_atomic(self):
        kf = make_filter()
        kf.update(2.0)
        for gate in [-1.0, float("nan"), float("inf")]:
            before = kf.snapshot()
            with self.assertRaises(ValueError):
                kf.update(None, max_mahalanobis_squared=gate)
            assert_snapshot_equal(self, before, kf.snapshot())
        result = kf.update(None)
        self.assertEqual(result.status, "missing")
        self.assertIsNone(result.mahalanobis_squared)
        self.assertIsNone(kf.snapshot()["log_likelihood"])
        assert_array_equal(kf.snapshot()["y"], [0.0])

    def test_owned_inputs_and_snapshot_outputs(self):
        x, p, f, q, h, r = [np.array(v) for v in
                           ([2.0], [[3.0]], [[1.0]], [[0.1]], [[1.0]], [[1.0]])]
        kf = StreamingKalmanFilter(x=x, P=p, F=f, Q=q, H=h, R=r)
        for value in (x, p, f, q, h, r):
            value.fill(100.0)
        assert_array_equal(kf.x, [2.0])
        assert_array_equal(kf.P, [[3.0]])
        for attribute in ("x", "P", "F", "Q", "H", "R"):
            getattr(kf, attribute).fill(-123)
        kf.predict()
        assert_allclose(kf.x, [2.0])
        assert_allclose(kf.P, [[3.1]])
        q = np.array([[0.2]])
        kf.set_process_model([[1.0]], q)
        q.fill(50.0)
        assert_allclose(kf.Q, [[0.2]])
        with self.assertRaises(AttributeError):
            kf.x = np.array([9.0])

    def test_model_setters_and_reset_are_atomic(self):
        kf = make_filter()
        kf.update(2.2)
        before = kf.snapshot()
        with self.assertRaises(ValueError):
            kf.set_process_model([[2.0]], [[-1.0]])
        assert_array_equal(kf.F, [[1.0]])
        assert_allclose(kf.Q, [[0.1]])
        with self.assertRaises(ValueError):
            kf.set_measurement_model([[2.0]], [[-1.0]])
        assert_array_equal(kf.H, [[1.0]])
        assert_array_equal(kf.R, [[1.0]])
        with self.assertRaises(ValueError):
            kf.reset([9.0], [[-1.0]])
        assert_snapshot_equal(self, before, kf.snapshot())
        kf.reset([9.0], [[2.0]])
        snapshot = kf.snapshot()
        for field in ("x", "x_prior", "x_post"):
            assert_array_equal(snapshot[field], [9.0])
        for field in ("P", "P_prior", "P_post"):
            assert_array_equal(snapshot[field], [[2.0]])
        for field in ("y", "S", "K"):
            self.assertFalse(np.any(snapshot[field]))
        self.assertIsNone(snapshot["log_likelihood"])
        self.assertIsNone(snapshot["mahalanobis"])
        assert_array_equal(kf.F, [[1.0]])

    def test_invalid_inputs_and_control_contract(self):
        kf = make_filter()
        for call in (
            lambda: kf.update(float("nan")),
            lambda: kf.update([1.0, 2.0]),
            lambda: kf.predict(u=[1.0]),
            lambda: kf.predict(B=[[1.0]]),
            lambda: kf.predict(alpha=0.5),
            lambda: kf.set_measurement_model([[1.0], [1.0]], np.eye(2)),
        ):
            before = kf.snapshot()
            with self.assertRaises(ValueError):
                call()
            assert_snapshot_equal(self, before, kf.snapshot())

    def test_singular_innovation_is_atomic(self):
        kf = make_filter(P=0.0, R=0.0)
        before = kf.snapshot()
        with self.assertRaisesRegex(ValueError, "innovation covariance"):
            kf.innovation(2.0)
        with self.assertRaisesRegex(ValueError, "innovation covariance"):
            kf.update(2.0)
        assert_snapshot_equal(self, before, kf.snapshot())

    def test_interleaved_instances_remain_independent(self):
        a, b = make_filter(), make_filter(x=[-5.0])
        separate_a, separate_b = make_filter(), make_filter(x=[-5.0])
        for za, zb in zip([2, 3, None, 4], [-4, -5, -3, None]):
            a.predict()
            b.predict()
            a.update(za)
            b.update(zb)
        for kf, values in ((separate_a, [2, 3, None, 4]), (separate_b, [-4, -5, -3, None])):
            for z in values:
                kf.predict()
                kf.update(z)
        assert_snapshot_equal(self, a.snapshot(), separate_a.snapshot())
        assert_snapshot_equal(self, b.snapshot(), separate_b.snapshot())


class ContinuousNoiseTests(unittest.TestCase):
    def test_filterpy_oracle_for_dimensions_orderings_and_units(self):
        for dim in (2, 3, 4):
            for dt in (0.0, 0.001, 0.3, 2.0):
                for density in (0.0, 0.7, 3.0):
                    for blocks in (1, 2):
                        for order in (False, True):
                            with self.subTest(dim=dim, dt=dt, blocks=blocks, order=order):
                                actual = Q_continuous_white_noise(dim, dt, density, blocks, order)
                                expected = reference_q(dim, dt, density, blocks, order)
                                assert_allclose(actual, expected, rtol=2e-13, atol=1e-15)

    def test_continuous_noise_composes_over_time(self):
        # Independent invariant: splitting a time interval yields the same Q.
        t1, t2, intensity = 0.13, 0.37, 0.8
        f2 = np.array([[1.0, t2], [0.0, 1.0]])
        q1 = Q_continuous_white_noise(2, t1, intensity)
        q2 = Q_continuous_white_noise(2, t2, intensity)
        total = Q_continuous_white_noise(2, t1+t2, intensity)
        assert_allclose(total, f2 @ q1 @ f2.T + q2, rtol=1e-14, atol=1e-15)

    def test_invalid_parameters(self):
        for args in ((1,), (5,), (True,), (2, -1), (2, 1, -1),
                     (2, 1, float("nan")), (2, 1, 1, 0), (2, 1, 1, True)):
            with self.subTest(args=args), self.assertRaises((ValueError, TypeError, OverflowError)):
                Q_continuous_white_noise(*args)


if __name__ == "__main__":
    unittest.main()
