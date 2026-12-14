"""Independent oracle and boundary tests for the supported FilterPy subset.

Run after installing FilterPy 1.4.5 and building/installing the Rust extension:
    python -m unittest discover -s tests -v

An explicit FILTERPY_UPSTREAM_PATH can select a checkout instead of the installed
reference. No upstream code is copied into this test suite.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import unittest

import numpy as np


REFERENCE = os.environ.get("FILTERPY_UPSTREAM_PATH")
if REFERENCE:
    sys.path.insert(0, str(Path(REFERENCE).resolve()))

from filterpy.kalman import KalmanFilter as ReferenceKalmanFilter
from filterpy.common import Q_discrete_white_noise as reference_white_noise
from filterpy_rust import KalmanFilter, batch_filter, rts_smoother
from filterpy_rust.common import Q_discrete_white_noise


RTOL = 2e-10
ATOL = 2e-11


def make_case(dim_x: int, dim_z: int, steps: int = 43, seed: int = 8129):
    """Well-conditioned, non-diagonal, reproducible linear-Gaussian systems."""
    rng = np.random.default_rng(seed + 131 * dim_x + 17 * dim_z)
    a = rng.normal(size=(dim_x, dim_x))
    orthogonal, _ = np.linalg.qr(a)
    eigenvalues = rng.uniform(0.75, 0.99, size=dim_x)
    F = (orthogonal * eigenvalues) @ orthogonal.T

    def covariance(size, scale):
        a = rng.normal(size=(size, size))
        return scale * (a @ a.T / size + np.eye(size) * 0.5)

    params = dict(
        x=rng.normal(size=(dim_x, 1)),
        P=covariance(dim_x, 1.0),
        F=F,
        Q=covariance(dim_x, 0.025),
        H=rng.normal(size=(dim_z, dim_x)),
        R=covariance(dim_z, 0.3),
    )
    latent = params["x"].copy()
    observations = np.empty((steps, dim_z))
    for i in range(steps):
        latent = F @ latent + rng.multivariate_normal(
            np.zeros(dim_x), params["Q"]
        ).reshape(-1, 1)
        observations[i] = (params["H"] @ latent).ravel() + rng.multivariate_normal(
            np.zeros(dim_z), params["R"]
        )
    return params, observations


def configured(cls, params, alpha=1.0):
    instance = cls(dim_x=params["F"].shape[0], dim_z=params["H"].shape[0])
    for name, value in params.items():
        setattr(instance, name, np.array(value, dtype=float, copy=True))
    instance.alpha = alpha
    return instance


def reference_measurements(zs, x):
    """FilterPy batch_filter expects column measurements for a column state.

Its batch implementation passes an explicit H to update(), so the convenient
reshape in update(z) is not applied. Supplying columns avoids NumPy broadcasting
for multivariate measurements and is the documented reference representation.
"""
    if np.ndim(x) == 1:
        measurements = [None if z is None else np.asarray(z).reshape(-1) for z in zs]
    else:
        measurements = [None if z is None else np.asarray(z).reshape(-1, 1) for z in zs]
    if any(z is None for z in measurements):
        # FilterPy 1.4.5 calls np.size(zs, 0). NumPy 2 rejects inferring a
        # homogeneous array from a mixed None/vector list; explicitly use the
        # documented object sequence without changing any measurement values.
        result = np.empty(len(measurements), dtype=object)
        for i, z in enumerate(measurements):
            result[i] = z
        return result
    return measurements


class FilterParityTests(unittest.TestCase):
    def assert_arrays(self, actual, expected):
        self.assertEqual(np.shape(actual), np.shape(expected))
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL)

    def assert_batch(self, actual, expected):
        self.assertEqual(len(actual), 4)
        for index, (got, want) in enumerate(zip(actual, expected)):
            with self.subTest(output=index):
                self.assert_arrays(got, want)

    def test_scalar_matches_analytic_result(self):
        """Independent scalar calculation prevents trusting either implementation blindly."""
        kf = KalmanFilter(dim_x=1, dim_z=1)
        kf.x = np.array([[2.0]])
        kf.P = np.array([[3.0]])
        kf.F = np.array([[1.0]])
        kf.Q = np.array([[0.5]])
        kf.H = np.array([[1.0]])
        kf.R = np.array([[0.5]])
        kf.predict()
        self.assert_arrays(kf.x, [[2.0]])
        self.assert_arrays(kf.P, [[3.5]])
        kf.update(4.0)
        self.assert_arrays(kf.x, [[3.75]])
        self.assert_arrays(kf.P, [[0.4375]])

    def test_stepwise_random_multivariate_oracle(self):
        for dim_x, dim_z in [(1, 1), (2, 1), (4, 2), (6, 3), (8, 4)]:
            for alpha in [1.0, 1.025]:
                with self.subTest(dim_x=dim_x, dim_z=dim_z, alpha=alpha):
                    params, zs = make_case(dim_x, dim_z)
                    reference = configured(ReferenceKalmanFilter, params, alpha)
                    candidate = configured(KalmanFilter, params, alpha)
                    for z in zs:
                        reference.predict()
                        candidate.predict()
                        self.assert_arrays(candidate.x, reference.x)
                        self.assert_arrays(candidate.P, reference.P)
                        self.assert_arrays(candidate.x_prior, reference.x_prior)
                        self.assert_arrays(candidate.P_prior, reference.P_prior)
                        reference.update(z)
                        candidate.update(z)
                        self.assert_arrays(candidate.x, reference.x)
                        self.assert_arrays(candidate.P, reference.P)
                        for attribute in ["K", "y", "S", "x_post", "P_post"]:
                            self.assert_arrays(getattr(candidate, attribute),
                                               getattr(reference, attribute))

    def test_function_batch_all_outputs_both_orders(self):
        for dim_x, dim_z in [(1, 1), (2, 1), (4, 2), (6, 3)]:
            for update_first in [False, True]:
                for alpha in [1.0, 1.025]:
                    with self.subTest(dim_x=dim_x, dim_z=dim_z,
                                      update_first=update_first, alpha=alpha):
                        params, zs = make_case(dim_x, dim_z)
                        reference = configured(ReferenceKalmanFilter, params, alpha)
                        expected = reference.batch_filter(
                            reference_measurements(zs, params["x"]),
                            update_first=update_first,
                        )
                        actual = batch_filter(zs, **params, alpha=alpha,
                                              update_first=update_first)
                        self.assert_batch(actual, expected)

    def test_stateful_batch_final_state_and_outputs(self):
        params, zs = make_case(4, 2)
        for update_first in [False, True]:
            with self.subTest(update_first=update_first):
                reference = configured(ReferenceKalmanFilter, params)
                candidate = configured(KalmanFilter, params)
                expected = reference.batch_filter(reference_measurements(zs, params["x"]),
                                                  update_first=update_first)
                actual = candidate.batch_filter(zs, update_first=update_first)
                self.assert_batch(actual, expected)
                self.assert_arrays(candidate.x, reference.x)
                self.assert_arrays(candidate.P, reference.P)

    def test_missing_observations_step_and_batch(self):
        params, zs = make_case(4, 2)
        with_missing = [None if i % 4 == 1 else z for i, z in enumerate(zs)]
        for update_first in [False, True]:
            with self.subTest(update_first=update_first):
                reference = configured(ReferenceKalmanFilter, params)
                candidate = configured(KalmanFilter, params)
                expected = reference.batch_filter(
                    reference_measurements(with_missing, params["x"]),
                    update_first=update_first,
                )
                actual = candidate.batch_filter(with_missing, update_first=update_first)
                self.assert_batch(actual, expected)
        reference = configured(ReferenceKalmanFilter, params)
        candidate = configured(KalmanFilter, params)
        for z in with_missing:
            reference.predict()
            candidate.predict()
            reference.update(z)
            candidate.update(z)
            self.assert_arrays(candidate.x, reference.x)
            self.assert_arrays(candidate.P, reference.P)

    def test_all_missing_batch_retains_previous_innovation_diagnostics(self):
        params, zs = make_case(4, 2, steps=1)
        for update_first in [False, True]:
            with self.subTest(update_first=update_first):
                reference = configured(ReferenceKalmanFilter, params)
                candidate = configured(KalmanFilter, params)
                reference.update(zs[0])
                candidate.update(zs[0])
                previous_gain = candidate.K.copy()
                previous_innovation = candidate.S.copy()
                expected = reference.batch_filter([None] * 4, update_first=update_first)
                actual = candidate.batch_filter([None] * 4, update_first=update_first)
                self.assert_batch(actual, expected)
                self.assert_arrays(candidate.K, reference.K)
                self.assert_arrays(candidate.S, reference.S)
                np.testing.assert_array_equal(candidate.K, previous_gain)
                np.testing.assert_array_equal(candidate.S, previous_innovation)
                self.assert_arrays(candidate.y, np.zeros((2, 1)))
                self.assert_arrays(candidate.x, reference.x)
                self.assert_arrays(candidate.P, reference.P)

    def test_control_input_and_single_step_overrides(self):
        params, zs = make_case(4, 2)
        reference = configured(ReferenceKalmanFilter, params)
        candidate = configured(KalmanFilter, params)
        B = np.array([[0.5, 0.0], [1.0, 0.0], [0.0, 0.5], [0.0, 1.0]])
        for i, z in enumerate(zs):
            u = np.array([[0.05 * np.cos(i)], [0.03 * np.sin(i)]])
            F = params["F"] * (0.99 if i % 2 else 1.01)
            Q = 0.02 if i % 3 else params["Q"]
            H = params["H"] * 1.02
            R = 0.3 if i % 3 else params["R"]
            reference.predict(u=u, B=B, F=F, Q=Q)
            candidate.predict(u=u, B=B, F=F, Q=Q)
            reference.update(z.reshape(-1, 1), R=R, H=H)
            candidate.update(z.reshape(-1, 1), R=R, H=H)
            self.assert_arrays(candidate.x, reference.x)
            self.assert_arrays(candidate.P, reference.P)
        # Per-call overrides should not replace persistent model parameters.
        for name in ["F", "Q", "H", "R"]:
            self.assert_arrays(getattr(candidate, name), params[name])

    def test_control_input_function_batch(self):
        params, zs = make_case(4, 2)
        B = np.array([[0.5], [1.0], [0.25], [0.5]])
        us = (0.02 * np.sin(np.arange(len(zs)))).reshape(-1, 1)
        reference = configured(ReferenceKalmanFilter, params)
        expected = reference.batch_filter(reference_measurements(zs, params["x"]),
                                          Bs=[B] * len(zs),
                                          us=[u.reshape(-1, 1) for u in us])
        actual = batch_filter(zs, **params, B=B, us=us)
        self.assert_batch(actual, expected)

    def test_noncontiguous_input_and_input_immutability(self):
        params, zs = make_case(4, 2, steps=80)
        # NumPy views exercise Python conversion, not just contiguous happy paths.
        observations = zs[::2]
        params["F"] = params["F"].T
        before = {key: value.copy() for key, value in params.items()}
        before_zs = zs.copy()
        reference = configured(ReferenceKalmanFilter, params)
        expected = reference.batch_filter(reference_measurements(observations, params["x"]))
        actual = batch_filter(observations, **params)
        self.assert_batch(actual, expected)
        for name, original in before.items():
            np.testing.assert_array_equal(params[name], original)
        np.testing.assert_array_equal(zs, before_zs)

    def test_covariance_remains_symmetric_positive_semidefinite(self):
        params, zs = make_case(6, 3, steps=1000)
        means, covariances, means_p, covariances_p = batch_filter(zs, **params)
        for values in [means, covariances, means_p, covariances_p]:
            self.assertTrue(np.all(np.isfinite(values)))
        np.testing.assert_allclose(covariances, covariances.swapaxes(-1, -2),
                                   rtol=1e-11, atol=1e-12)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(covariances).min()), -1e-11)

    def test_flat_state_shape_and_values(self):
        params, zs = make_case(4, 2)
        params["x"] = params["x"].reshape(-1)
        for update_first in [False, True]:
            with self.subTest(update_first=update_first):
                reference = configured(ReferenceKalmanFilter, params)
                candidate = configured(KalmanFilter, params)
                expected = reference.batch_filter(zs, update_first=update_first)
                actual = batch_filter(zs, **params, update_first=update_first)
                self.assert_batch(actual, expected)
                self.assert_batch(candidate.batch_filter(zs, update_first=update_first), expected)
                self.assert_arrays(candidate.x, reference.x)

    def test_empty_sequences_preserve_state_and_shapes(self):
        params, _ = make_case(4, 2)
        for flat in [False, True]:
            if flat:
                params["x"] = params["x"].reshape(-1)
            for zs in [[], np.empty((0, 2))]:
                with self.subTest(flat=flat, container=type(zs).__name__):
                    reference = configured(ReferenceKalmanFilter, params)
                    candidate = configured(KalmanFilter, params)
                    expected = reference.batch_filter(zs)
                    self.assert_batch(batch_filter(zs, **params), expected)
                    self.assert_batch(candidate.batch_filter(zs), expected)
                    self.assert_arrays(candidate.x, reference.x)
                    self.assert_arrays(candidate.P, reference.P)

    def test_likelihood_and_mahalanobis_match_reference(self):
        params, zs = make_case(4, 2, steps=17)
        # FilterPy 1.4.5 calls float() on y.T @ SI @ y. New NumPy rejects
        # conversion of a (1, 1) array, while a supported flat state produces
        # a scalar. Keep the real upstream oracle, using its valid flat input;
        # the candidate still uses columns, so its column diagnostics are tested.
        reference_params = dict(params, x=params["x"].ravel())
        reference = configured(ReferenceKalmanFilter, reference_params)
        candidate = configured(KalmanFilter, params)
        for z in zs:
            reference.predict()
            candidate.predict()
            reference.update(z)
            candidate.update(z)
            for attribute in ["log_likelihood", "likelihood", "mahalanobis"]:
                with self.subTest(attribute=attribute):
                    np.testing.assert_allclose(getattr(candidate, attribute),
                                               getattr(reference, attribute),
                                               rtol=RTOL, atol=ATOL)

    def test_valid_extreme_density_returns_infinite_likelihood(self):
        # Density, unlike probability mass, can exceed one. This valid, very
        # narrow Gaussian has a finite log-density beyond float64 exp's range.
        # Avoid a NumPy inverse oracle: 1 / 1e-320 itself overflows float64.
        candidate = KalmanFilter(dim_x=2, dim_z=2)
        candidate.x = np.zeros((2, 1))
        candidate.P = np.zeros((2, 2))
        candidate.H = np.zeros((2, 2))
        candidate.R = np.eye(2) * 1e-320
        candidate.update([0.0, 0.0])
        expected_log_density = -np.log(2.0 * np.pi) - np.log(1e-320)
        self.assertTrue(np.isfinite(candidate.log_likelihood))
        np.testing.assert_allclose(candidate.log_likelihood, expected_log_density,
                                   rtol=1e-12, atol=1e-12)
        self.assertTrue(np.isposinf(candidate.likelihood))
        self.assertEqual(candidate.mahalanobis, 0.0)

    def test_white_noise_helper_matches_reference(self):
        for dim in [2, 3, 4]:
            for block_size in [1, 2, 3]:
                for order_by_dim in [False, True]:
                    with self.subTest(dim=dim, block_size=block_size,
                                      order_by_dim=order_by_dim):
                        kwargs = dict(dim=dim, dt=0.13, var=0.07,
                                      block_size=block_size, order_by_dim=order_by_dim)
                        self.assert_arrays(Q_discrete_white_noise(**kwargs),
                                           reference_white_noise(**kwargs))

    def test_rts_fixed_model_matches_reference_for_both_state_ranks(self):
        for dim_x, dim_z in [(1, 1), (4, 2), (6, 3)]:
            params, zs = make_case(dim_x, dim_z, steps=37)
            for flat in [False, True]:
                with self.subTest(dim_x=dim_x, dim_z=dim_z, flat=flat):
                    model = {key: value.copy() for key, value in params.items()}
                    if flat:
                        model["x"] = model["x"].reshape(-1)
                    reference = configured(ReferenceKalmanFilter, model)
                    candidate = configured(KalmanFilter, model)
                    means, covs, _, _ = reference.batch_filter(
                        reference_measurements(zs, model["x"])
                    )
                    before_means, before_covs = means.copy(), covs.copy()
                    expected = reference.rts_smoother(means, covs)
                    actual = rts_smoother(means, covs, F=model["F"], Q=model["Q"])
                    self.assert_batch(actual, expected)
                    self.assert_batch(candidate.rts_smoother(means, covs), expected)
                    np.testing.assert_array_equal(means, before_means)
                    np.testing.assert_array_equal(covs, before_covs)
                    # No future observation exists at the final step.
                    self.assert_arrays(actual[0][-1], means[-1])
                    self.assert_arrays(actual[1][-1], covs[-1])
                    # Conditioning on future observations cannot add uncertainty.
                    self.assertGreaterEqual(
                        float(np.linalg.eigvalsh(covs - actual[1]).min()), -1e-10
                    )

    def test_rts_empty_and_single_sample_match_reference(self):
        params, zs = make_case(2, 1, steps=1)
        for flat in [False, True]:
            model = {key: value.copy() for key, value in params.items()}
            if flat:
                model["x"] = model["x"].reshape(-1)
            for count in [0, 1]:
                with self.subTest(flat=flat, count=count):
                    reference = configured(ReferenceKalmanFilter, model)
                    means, covs, _, _ = reference.batch_filter(
                        reference_measurements(zs[:count], model["x"])
                    )
                    expected = reference.rts_smoother(means, covs)
                    self.assert_batch(
                        rts_smoother(means, covs, F=model["F"], Q=model["Q"]),
                        expected,
                    )


class ValidationTests(unittest.TestCase):
    def test_invalid_dimensions(self):
        for dim_x, dim_z in [(0, 1), (1, 0), (-1, 1), (1, -1)]:
            with self.subTest(dim_x=dim_x, dim_z=dim_z):
                with self.assertRaises((ValueError, OverflowError)):
                    KalmanFilter(dim_x=dim_x, dim_z=dim_z)

    def test_invalid_measurement_is_rejected_without_state_mutation(self):
        params, _ = make_case(4, 2)
        for z in [np.array([1.0]), np.array([1.0, np.nan]),
                  np.array([np.inf, 0.0])]:
            with self.subTest(z=z):
                kf = configured(KalmanFilter, params)
                x, P = kf.x.copy(), kf.P.copy()
                with self.assertRaises((ValueError, TypeError)):
                    kf.update(z)
                np.testing.assert_array_equal(kf.x, x)
                np.testing.assert_array_equal(kf.P, P)

    def test_singular_innovation_is_rejected_without_state_mutation(self):
        kf = KalmanFilter(dim_x=2, dim_z=2)
        kf.x = np.array([[2.0], [3.0]])
        kf.P = np.eye(2)
        kf.H = np.zeros((2, 2))
        kf.R = np.zeros((2, 2))
        x, P = kf.x.copy(), kf.P.copy()
        with self.assertRaises((ValueError, np.linalg.LinAlgError)):
            kf.update([1.0, 2.0])
        np.testing.assert_array_equal(kf.x, x)
        np.testing.assert_array_equal(kf.P, P)

    def test_invalid_predict_override_is_rejected_without_state_mutation(self):
        params, _ = make_case(4, 2)
        for override in [{"F": np.eye(3)}, {"Q": np.full((4, 4), np.nan)}]:
            with self.subTest(override=override):
                kf = configured(KalmanFilter, params)
                x, P = kf.x.copy(), kf.P.copy()
                with self.assertRaises((ValueError, TypeError)):
                    kf.predict(**override)
                np.testing.assert_array_equal(kf.x, x)
                np.testing.assert_array_equal(kf.P, P)

    def test_nonfinite_batch_and_wrong_shape_are_rejected(self):
        params, zs = make_case(4, 2)
        for values in [np.full_like(zs, np.nan), np.full_like(zs, np.inf),
                       np.zeros((len(zs), 3))]:
            with self.subTest(shape=values.shape):
                with self.assertRaises((ValueError, TypeError)):
                    batch_filter(values, **params)

    def test_invalid_alpha_is_rejected(self):
        for alpha in [-1.0, 0.0, 0.9, np.nan, np.inf]:
            with self.subTest(alpha=alpha):
                params, zs = make_case(2, 1)
                with self.assertRaises((ValueError, TypeError)):
                    batch_filter(zs, **params, alpha=alpha)

    def test_unsupported_batch_options_fail_explicitly(self):
        params, zs = make_case(2, 1, steps=3)
        for option, value in [
            ("Fs", [params["F"]] * 3), ("Qs", [params["Q"]] * 3),
            ("Hs", [params["H"]] * 3), ("Rs", [params["R"]] * 3),
            ("Bs", [np.ones((2, 1))] * 3), ("saver", object()),
        ]:
            with self.subTest(option=option):
                candidate = configured(KalmanFilter, params)
                x, P = candidate.x.copy(), candidate.P.copy()
                with self.assertRaises(NotImplementedError):
                    candidate.batch_filter(zs, **{option: value})
                np.testing.assert_array_equal(candidate.x, x)
                np.testing.assert_array_equal(candidate.P, P)

    def test_rts_rejects_unsupported_models_and_options(self):
        params, zs = make_case(2, 1, steps=5)
        means, covs, _, _ = batch_filter(zs, **params)
        for mode in ["alpha", "predict_control", "batch_control"]:
            with self.subTest(mode=mode):
                candidate = configured(KalmanFilter, params)
                if mode == "alpha":
                    candidate.alpha = 1.01
                elif mode == "predict_control":
                    candidate.predict(u=[0.1], B=np.ones((2, 1)))
                else:
                    candidate.B = np.ones((2, 1))
                    candidate.batch_filter(zs, us=np.ones((len(zs), 1)) * 0.1)
                with self.assertRaises(NotImplementedError):
                    candidate.rts_smoother(means, covs)
        for name, value in [("Fs", [params["F"]] * 5),
                            ("Qs", [params["Q"]] * 5), ("inv", np.linalg.inv)]:
            with self.subTest(option=name):
                candidate = configured(KalmanFilter, params)
                with self.assertRaises(NotImplementedError):
                    candidate.rts_smoother(means, covs, **{name: value})

    def test_late_batch_failure_does_not_commit_partial_state(self):
        candidate = KalmanFilter(dim_x=1, dim_z=1)
        candidate.x = np.array([[2.0]])
        candidate.P = np.array([[1.0]])
        candidate.F = np.array([[1.0]])
        candidate.Q = np.array([[0.0]])
        candidate.H = np.array([[1.0]])
        candidate.R = np.array([[0.0]])
        # Establish nontrivial diagnostics while retaining stored R=0.
        candidate.update(1.5, R=1.0)
        fields = ["x", "P", "x_prior", "P_prior", "x_post", "P_post", "K", "S", "y", "z"]
        before = {name: getattr(candidate, name).copy() for name in fields}
        before_statistics = (candidate.log_likelihood, candidate.likelihood,
                             candidate.mahalanobis)
        # The first zero-noise observation is valid and drives P to zero.
        # The second has singular innovation covariance. The public object
        # must retain its entire pre-call state instead of the partial result.
        with self.assertRaises((ValueError, np.linalg.LinAlgError)):
            candidate.batch_filter([[2.0], [3.0]])
        for name in fields:
            np.testing.assert_array_equal(getattr(candidate, name), before[name])
        self.assertEqual((candidate.log_likelihood, candidate.likelihood,
                          candidate.mahalanobis), before_statistics)

    def test_batch_rejects_model_dimensions_inconsistent_with_instance(self):
        params, zs = make_case(2, 1, steps=1)
        for mismatch in ["measurement_dimension", "state_dimension"]:
            with self.subTest(mismatch=mismatch):
                candidate = configured(KalmanFilter, params)
                candidate.update(zs[0])
                if mismatch == "measurement_dimension":
                    # Internally consistent as a 2-measurement native model,
                    # but this public object was constructed with dim_z=1.
                    candidate.H, candidate.R = np.eye(2), np.eye(2)
                    observations = np.zeros((3, 2))
                else:
                    # Similarly, assignment must not silently change dim_x.
                    candidate.x = np.zeros((3, 1))
                    candidate.P = np.eye(3)
                    candidate.F, candidate.Q = np.eye(3), np.eye(3) * 0.1
                    candidate.H = np.array([[1.0, 0.0, 0.0]])
                    observations = np.zeros((3, 1))
                fields = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
                          "K", "S", "y", "z", "F", "Q", "H", "R"]
                before = {name: getattr(candidate, name).copy() for name in fields}
                before_statistics = (candidate.log_likelihood, candidate.likelihood,
                                     candidate.mahalanobis)
                with self.assertRaises((ValueError, TypeError)):
                    candidate.batch_filter(observations)
                for name in fields:
                    np.testing.assert_array_equal(getattr(candidate, name), before[name])
                self.assertEqual((candidate.log_likelihood, candidate.likelihood,
                                  candidate.mahalanobis), before_statistics)


if __name__ == "__main__":
    unittest.main()
