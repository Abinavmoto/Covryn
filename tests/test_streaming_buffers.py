"""Numerical, transactional, and ownership contracts for caller-owned buffers."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from filterpy.kalman import KalmanFilter as ReferenceFilter

from filterpy_rust import StreamingKalmanFilter, UpdateResult


DIMENSIONS = ((1, 1), (2, 1), (4, 2), (6, 3), (6, 4), (3, 2))


def model(dim_x=2, dim_z=1):
    """Deterministic, well-conditioned models with dense covariance and H."""
    rng = np.random.default_rng(8137 + 100 * dim_x + dim_z)
    a = rng.normal(size=(dim_x, dim_x))
    b = rng.normal(size=(dim_x, dim_x))
    c = rng.normal(size=(dim_z, dim_z))
    return dict(
        x=rng.normal(size=dim_x),
        P=a @ a.T / dim_x + np.eye(dim_x),
        F=0.9 * np.eye(dim_x) + rng.normal(scale=0.015, size=(dim_x, dim_x)),
        Q=0.01 * (b @ b.T / dim_x + np.eye(dim_x)),
        H=np.eye(dim_z, dim_x) + rng.normal(scale=0.3, size=(dim_z, dim_x)),
        R=0.2 * (c @ c.T / dim_z + np.eye(dim_z)),
    )


def snapshot(kf):
    result = kf.snapshot()
    result.update({name: getattr(kf, name) for name in ("F", "Q", "H", "R")})
    return result


def into(kf, z, x_out, p_out, threshold=None, *, native=False):
    if native:
        return kf._native.update_into(z, x_out, p_out, threshold)
    return kf.update_into(z, x_out, p_out, max_mahalanobis_squared=threshold)


def copy_into(kf, x_out, p_out, *, native=False):
    target = kf._native if native else kf
    return target.copy_state_into(x_out, p_out)


class StreamingBufferTests(unittest.TestCase):
    def assert_snapshot_equal(self, before, after):
        self.assertEqual(set(before), set(after))
        for name, value in before.items():
            if isinstance(value, np.ndarray):
                assert_array_equal(value, after[name], err_msg=name)
            else:
                self.assertEqual(value, after[name], name)

    def assert_atomic_error(self, kf, call, *buffers):
        before = snapshot(kf)
        saved = [np.asarray(value).copy() for value in buffers]
        with self.assertRaises((ValueError, TypeError)):
            call()
        self.assert_snapshot_equal(before, snapshot(kf))
        for value, expected in zip(buffers, saved):
            assert_array_equal(np.asarray(value), expected)

    def test_histories_match_filterpy_and_existing_update(self):
        # Include every optimized dimension and a generic fallback. Comparing
        # complete histories catches changes to rejection/missing diagnostics,
        # not just changes to the final state.
        for dim_x, dim_z in DIMENSIONS:
            for native in (False, True):
                with self.subTest(dim_x=dim_x, dim_z=dim_z, native=native):
                    initial = model(dim_x, dim_z)
                    kf = StreamingKalmanFilter(**initial)
                    existing = StreamingKalmanFilter(**initial)
                    ref = ReferenceFilter(dim_x=dim_x, dim_z=dim_z)
                    for name, value in initial.items():
                        setattr(ref, name, value.copy())
                    ref.alpha = 1.001
                    rng = np.random.default_rng(431 + dim_x + dim_z)
                    measurement = np.empty(dim_z)
                    x_out = np.empty(dim_x)
                    p_out = np.empty((dim_x, dim_x))
                    for step in range(30):
                        kf.predict(alpha=ref.alpha)
                        existing.predict(alpha=ref.alpha)
                        ref.predict()
                        before = snapshot(kf)
                        if step % 6 == 2:
                            z, threshold, expected_status = None, 9.0, "missing"
                            expected_nis = None
                        else:
                            measurement[:] = ref.H @ ref.x + rng.normal(scale=0.4, size=dim_z)
                            if step % 6 == 4:
                                measurement += 100.0
                                threshold, expected_status = 0.0, "rejected"
                            else:
                                threshold, expected_status = None, "accepted"
                            z = measurement
                            residual = z - ref.H @ ref.x
                            covariance = ref.H @ ref.P @ ref.H.T + ref.R
                            expected_nis = residual @ np.linalg.solve(covariance, residual)
                        # NaN-filled outputs are valid destination storage.
                        x_out.fill(np.nan)
                        p_out.fill(np.nan)
                        result = into(kf, z, x_out, p_out, threshold, native=native)
                        ordinary = existing.update(z, max_mahalanobis_squared=threshold)
                        if native:
                            status, nis = result
                        else:
                            self.assertIsInstance(result, UpdateResult)
                            status, nis = result.status, result.mahalanobis_squared
                        self.assertEqual(status, expected_status)
                        self.assertEqual(status, ordinary.status)
                        if expected_nis is None:
                            self.assertIsNone(nis)
                        else:
                            assert_allclose(nis, expected_nis, rtol=2e-10, atol=2e-11)
                        if expected_status == "rejected":
                            self.assert_snapshot_equal(before, snapshot(kf))
                        else:
                            ref.update(z)
                        assert_allclose(x_out, ref.x, rtol=2e-10, atol=2e-11)
                        assert_allclose(p_out, ref.P, rtol=2e-10, atol=2e-11)
                        assert_array_equal(x_out, kf.x)
                        assert_array_equal(p_out, kf.P)
                        self.assert_snapshot_equal(snapshot(existing), snapshot(kf))
                        if expected_status == "accepted":
                            current = kf.snapshot()
                            for name in ("y", "S", "K"):
                                expected = getattr(ref, name)
                                if name == "y":
                                    expected = expected.reshape(-1)
                                assert_allclose(current[name], expected, rtol=2e-10, atol=2e-11)
                            assert_allclose(current["log_likelihood"], ref.log_likelihood,
                                            rtol=2e-10, atol=2e-11)
                            assert_allclose(current["mahalanobis"], ref.mahalanobis,
                                            rtol=2e-10, atol=2e-11)
                        # Neither native scratch reuse nor borrowed arrays may
                        # leave the accepted measurement attached to state.
                        current = snapshot(kf)
                        measurement.fill(-1e9)
                        self.assert_snapshot_equal(current, snapshot(kf))

    def test_update_into_only_corrects_and_accepts_gate_equality(self):
        kf = StreamingKalmanFilter(x=[2.0], P=[[3.0]], F=[[2.0]], Q=[[9.0]],
                                   H=[[1.0]], R=[[1.0]])
        x_out, p_out = np.empty(1), np.empty((1, 1))
        result = kf.update_into(4.0, x_out, p_out, max_mahalanobis_squared=1.0)
        self.assertEqual(result, UpdateResult("accepted", 1.0))
        assert_allclose(x_out, [3.5], rtol=0, atol=1e-14)
        assert_allclose(p_out, [[0.75]], rtol=0, atol=1e-14)
        assert_array_equal(kf.snapshot()["x_prior"], [2.0])

    def test_copy_state_and_returned_properties_remain_independent(self):
        for native in (False, True):
            with self.subTest(native=native):
                kf = StreamingKalmanFilter(**model(4, 2))
                kf.update([0.2, -0.5])
                kf.predict()
                before = snapshot(kf)
                x_out, p_out = np.empty(4), np.empty((4, 4))
                self.assertIsNone(copy_into(kf, x_out, p_out, native=native))
                assert_array_equal(x_out, before["x"])
                assert_array_equal(p_out, before["P"])
                self.assert_snapshot_equal(before, snapshot(kf))
                x_out.fill(123.0)
                p_out.fill(-456.0)
                for name in ("x", "P", "F", "Q", "H", "R"):
                    getattr(kf, name).fill(789.0)
                self.assert_snapshot_equal(before, snapshot(kf))
                into(kf, np.array([0.3, -0.4]), x_out, p_out, native=native)
                after = snapshot(kf)
                x_out.fill(-123.0)
                p_out.fill(456.0)
                self.assert_snapshot_equal(after, snapshot(kf))

    def test_disjoint_views_in_shared_history_storage_are_supported(self):
        n, m, steps = 4, 2, 12
        width = n + n * n + m
        for native in (False, True):
            with self.subTest(native=native):
                kf = StreamingKalmanFilter(**model(n, m))
                ordinary = StreamingKalmanFilter(**model(n, m))
                history = np.full((steps, width), -321.0)
                for step in range(steps):
                    kf.predict()
                    ordinary.predict()
                    row = history[step]
                    x_out = row[:n]
                    p_out = row[n:n + n * n].reshape(n, n)
                    z = row[-m:]
                    z[:] = [0.1 * step, -0.2 * step]
                    self.assertTrue(x_out.flags.c_contiguous and p_out.flags.c_contiguous)
                    self.assertFalse(np.shares_memory(x_out, p_out))
                    self.assertFalse(np.shares_memory(z, p_out))
                    expected = history.copy()
                    into(kf, z, x_out, p_out, native=native)
                    ordinary.update(z)
                    expected[step, :n] = ordinary.x
                    expected[step, n:n + n * n] = ordinary.P.reshape(-1)
                    assert_array_equal(history, expected)
                    # Copying into the same disjoint row slices is also valid.
                    self.assertIsNone(copy_into(kf, x_out, p_out, native=native))
                    assert_array_equal(history, expected)

    def test_invalid_output_buffers_are_rejected_before_any_mutation(self):
        def readonly(value):
            value.flags.writeable = False
            return value

        # A valid destination paired with an invalid one must stay untouched.
        invalid = (
            ("column state", lambda: (np.zeros((2, 1)), np.zeros((2, 2)))),
            ("short state", lambda: (np.zeros(1), np.zeros((2, 2)))),
            ("flat covariance", lambda: (np.zeros(2), np.zeros(4))),
            ("wide covariance", lambda: (np.zeros(2), np.zeros((2, 3)))),
            ("float32 state", lambda: (np.zeros(2, dtype=np.float32), np.zeros((2, 2)))),
            ("float32 covariance", lambda: (np.zeros(2), np.zeros((2, 2), dtype=np.float32))),
            ("integer state", lambda: (np.zeros(2, dtype=np.int64), np.zeros((2, 2)))),
            ("integer covariance", lambda: (np.zeros(2), np.zeros((2, 2), dtype=np.int64))),
            ("readonly state", lambda: (readonly(np.zeros(2)), np.zeros((2, 2)))),
            ("readonly covariance", lambda: (np.zeros(2), readonly(np.zeros((2, 2))))),
            ("strided state", lambda: (np.zeros(4)[::2], np.zeros((2, 2)))),
            ("reversed state", lambda: (np.zeros(2)[::-1], np.zeros((2, 2)))),
            ("Fortran covariance", lambda: (np.zeros(2), np.zeros((2, 2), order="F"))),
            ("padded covariance", lambda: (np.zeros(2), np.zeros((2, 3))[:, :2])),
            ("reversed covariance", lambda: (np.zeros(2), np.zeros((2, 2))[:, ::-1])),
            ("list state", lambda: ([0.0, 0.0], np.zeros((2, 2)))),
            ("list covariance", lambda: (np.zeros(2), [[0.0, 0.0], [0.0, 0.0]])),
        )
        for name, factory in invalid:
            for native in (False, True):
                for operation in ("update", "copy"):
                    with self.subTest(buffer=name, native=native, operation=operation):
                        kf = StreamingKalmanFilter(**model())
                        kf.update([0.5])
                        kf.predict()
                        x_out, p_out = factory()
                        if operation == "update":
                            call = lambda: into(kf, np.array([0.3]), x_out, p_out, native=native)
                        else:
                            call = lambda: copy_into(kf, x_out, p_out, native=native)
                        self.assert_atomic_error(kf, call, x_out, p_out)

    def test_overlapping_outputs_are_rejected_including_missing_observations(self):
        for native in (False, True):
            for partial in (False, True):
                for operation in ("accepted", "missing", "copy"):
                    with self.subTest(native=native, partial=partial, operation=operation):
                        kf = StreamingKalmanFilter(**model())
                        kf.update([0.5])
                        kf.predict()
                        storage = np.arange(6, dtype=np.float64)
                        x_out = storage[1:3] if partial else storage[:2]
                        p_out = storage[:4].reshape(2, 2)
                        self.assertTrue(np.shares_memory(x_out, p_out))
                        if operation == "copy":
                            call = lambda: copy_into(kf, x_out, p_out, native=native)
                        else:
                            z = None if operation == "missing" else np.array([0.2])
                            call = lambda: into(kf, z, x_out, p_out, native=native)
                        self.assert_atomic_error(kf, call, storage)

    def test_outputs_with_independent_memoryview_owners_cannot_overlap(self):
        # np.frombuffer creates a fresh memoryview owner on each call, even
        # when both arrays point into the same bytearray. Base-object identity
        # therefore cannot establish that the output regions are disjoint.
        for native in (False, True):
            for offset in (0, 8):
                for operation in ("accepted", "missing", "copy"):
                    with self.subTest(native=native, offset=offset, operation=operation):
                        kf = StreamingKalmanFilter(**model())
                        kf.update([0.5])
                        kf.predict()
                        storage = bytearray(6 * 8)
                        x_out = np.frombuffer(storage, dtype=np.float64, count=2, offset=offset)
                        p_out = np.frombuffer(storage, dtype=np.float64, count=4).reshape(2, 2)
                        self.assertIsNot(x_out.base, p_out.base.base)
                        self.assertTrue(np.shares_memory(x_out, p_out))
                        if operation == "copy":
                            call = lambda: copy_into(kf, x_out, p_out, native=native)
                        else:
                            z = None if operation == "missing" else np.array([0.2])
                            call = lambda: into(kf, z, x_out, p_out, native=native)
                        self.assert_atomic_error(kf, call, x_out, p_out)

    def test_independent_memoryview_measurements_cannot_alias_outputs(self):
        for native in (False, True):
            for source in ("state", "covariance row", "covariance column", "reversed column"):
                with self.subTest(native=native, source=source):
                    kf = StreamingKalmanFilter(**model(2, 2))
                    kf.update([0.4, 0.2])
                    kf.predict()
                    storage = bytearray(6 * 8)
                    x_out = np.frombuffer(storage, dtype=np.float64, count=2)
                    p_out = np.frombuffer(storage, dtype=np.float64, count=4, offset=16).reshape(2, 2)
                    x_out[:] = [0.3, 0.1]
                    p_out[:] = [[0.4, 0.2], [0.1, 0.3]]
                    if source == "state":
                        z = np.frombuffer(storage, dtype=np.float64, count=2)
                    else:
                        matrix = np.frombuffer(storage, dtype=np.float64, count=4, offset=16).reshape(2, 2)
                        z = matrix[0] if source == "covariance row" else matrix[:, 0]
                        if source == "reversed column":
                            z = z[::-1]
                    self.assertTrue(np.shares_memory(z, x_out) or np.shares_memory(z, p_out))
                    self.assert_atomic_error(
                        kf, lambda: into(kf, z, x_out, p_out, native=native),
                        x_out, p_out, z,
                    )

    def test_disjoint_interleaved_measurements_with_independent_owners_are_supported(self):
        for native in (False, True):
            for reverse in (False, True):
                with self.subTest(native=native, reverse=reverse):
                    kf = StreamingKalmanFilter(**model(1, 2))
                    ordinary = StreamingKalmanFilter(**model(1, 2))
                    storage = bytearray(7 * 8)
                    x_out = np.frombuffer(storage, dtype=np.float64, count=1, offset=16)
                    p_out = np.frombuffer(storage, dtype=np.float64, count=1, offset=24).reshape(1, 1)
                    z = np.frombuffer(storage, dtype=np.float64)[1::4]
                    if reverse:
                        z = z[::-1]
                    z[:] = [0.3, -0.2]
                    self.assertFalse(np.shares_memory(z, x_out))
                    self.assertFalse(np.shares_memory(z, p_out))
                    self.assertTrue(np.may_share_memory(z, x_out))
                    # Both outputs lie inside z's enclosing address range but
                    # between its two elements, so no actual bytes overlap.
                    expected = ordinary.update(z.copy())
                    result = into(kf, z, x_out, p_out, native=native)
                    self.assertEqual(result[0] if native else result.status, expected.status)
                    assert_array_equal(x_out, ordinary.x)
                    assert_array_equal(p_out, ordinary.P)
                    assert_array_equal(z, [0.3, -0.2])

    def test_unaligned_contiguous_measurements_fail_without_mutation(self):
        for native in (False, True):
            for operation in ("update", "update_into", "innovation"):
                with self.subTest(native=native, operation=operation):
                    kf = StreamingKalmanFilter(**model(2, 2))
                    kf.update([0.4, 0.2])
                    kf.predict()
                    z = np.ndarray(2, dtype=np.float64, buffer=bytearray(17), offset=1)
                    z[:] = [0.3, -0.2]
                    self.assertTrue(z.flags.c_contiguous)
                    self.assertFalse(z.flags.aligned)
                    x_out, p_out = np.full(2, 77.0), np.full((2, 2), -88.0)
                    target = kf._native if native else kf
                    if operation == "update_into":
                        call = lambda: into(kf, z, x_out, p_out, native=native)
                    elif operation == "innovation":
                        call = lambda: target.innovation(z)
                    else:
                        call = lambda: target.update(z)
                    self.assert_atomic_error(kf, call, x_out, p_out, z)

    def test_byte_strided_measurements_are_normalized_or_rejected_safely(self):
        # NumPy allows byte strides that cannot form a Rust f64 slice/view.
        # Truncating 23-byte strides to element strides would read offset 32,
        # which is an output here despite not belonging to the measurement.
        for native in (False, True):
            for reverse in (False, True):
                with self.subTest(native=native, reverse=reverse):
                    kf = StreamingKalmanFilter(**model(1, 3))
                    ordinary = StreamingKalmanFilter(**model(1, 3))
                    storage = bytearray(80)
                    x_out = np.frombuffer(storage, dtype=np.float64, count=1, offset=32)
                    p_out = np.frombuffer(storage, dtype=np.float64, count=1, offset=64).reshape(1, 1)
                    z = np.ndarray(
                        3, dtype=np.float64, buffer=storage,
                        offset=46 if reverse else 0, strides=(-23 if reverse else 23,),
                    )
                    z[:] = [0.3, -0.2, 0.5]
                    self.assertFalse(z.flags.aligned)
                    self.assertFalse(np.shares_memory(z, x_out))
                    self.assertFalse(np.shares_memory(z, p_out))
                    if native:
                        for call in (
                            lambda: kf._native.update(z),
                            lambda: kf._native.innovation(z),
                            lambda: into(kf, z, x_out, p_out, native=True),
                        ):
                            self.assert_atomic_error(kf, call, x_out, p_out, z)
                    else:
                        # The public facade copies noncontiguous observations
                        # using NumPy, preserving their actual byte strides.
                        expected = ordinary.update(z.copy())
                        result = into(kf, z, x_out, p_out)
                        self.assertEqual(result.status, expected.status)
                        assert_array_equal(x_out, ordinary.x)
                        assert_array_equal(p_out, ordinary.P)
                        assert_array_equal(z, [0.3, -0.2, 0.5])

    def test_measurement_output_aliases_are_rejected_before_normalization(self):
        for native in (False, True):
            for source in ("state", "covariance row", "covariance column"):
                with self.subTest(native=native, source=source):
                    kf = StreamingKalmanFilter(**model(2, 2))
                    kf.update([0.4, 0.2])
                    kf.predict()
                    x_out = np.array([0.3, 0.1])
                    p_out = np.array([[0.4, 0.2], [0.1, 0.3]])
                    if source == "state":
                        z = x_out
                    elif source == "covariance row":
                        z = p_out[0]
                    else:
                        # Public normalization normally copies this strided
                        # input, but the original measurement still aliases.
                        z = p_out[:, 0]
                    self.assert_atomic_error(
                        kf, lambda: into(kf, z, x_out, p_out, native=native),
                        x_out, p_out, z,
                    )

    def test_invalid_measurements_and_gates_preserve_state_and_outputs(self):
        bad_measurements = (
            np.array([np.nan]), np.array([np.inf]), np.array([-np.inf]),
            np.array([]), np.array([0.1, 0.2]), np.array([[0.1, 0.2]]),
        )
        for native in (False, True):
            kf = StreamingKalmanFilter(**model())
            ordinary = StreamingKalmanFilter(**model())
            for f in (kf, ordinary):
                f.update([0.3])
                f.predict()
            for z in bad_measurements:
                with self.subTest(native=native, measurement=z):
                    x_out, p_out = np.full(2, 77.0), np.full((2, 2), -88.0)
                    self.assert_atomic_error(
                        kf, lambda: into(kf, z, x_out, p_out, native=native),
                        x_out, p_out, z,
                    )
            for threshold in (-1.0, np.nan, np.inf, -np.inf, "invalid"):
                for z in (None, np.array([0.2])):
                    with self.subTest(native=native, threshold=threshold, missing=z is None):
                        x_out, p_out = np.full(2, 77.0), np.full((2, 2), -88.0)
                        self.assert_atomic_error(
                            kf, lambda: into(kf, z, x_out, p_out, threshold, native=native),
                            x_out, p_out,
                        )
            # Invalid measurements must not poison the reused native scratch.
            into(kf, np.array([0.6]), x_out, p_out, native=native)
            ordinary.update([0.6])
            self.assert_snapshot_equal(snapshot(ordinary), snapshot(kf))
            assert_array_equal(x_out, ordinary.x)
            assert_array_equal(p_out, ordinary.P)

    def test_singular_and_overflowing_corrections_are_atomic(self):
        for n, m in ((2, 1), (3, 2)):
            for native in (False, True):
                for failure in ("singular", "overflow"):
                    with self.subTest(dim_x=n, dim_z=m, native=native, failure=failure):
                        kf = StreamingKalmanFilter(**model(n, m))
                        kf.update(np.zeros(m))
                        kf.predict()
                        if failure == "singular":
                            kf.set_measurement_model(np.zeros((m, n)), np.zeros((m, m)))
                            z = np.ones(m)
                        else:
                            # Finite inputs can overflow the NIS calculation.
                            z = np.full(m, 1e308)
                        x_out, p_out = np.full(n, 31.0), np.full((n, n), -19.0)
                        self.assert_atomic_error(
                            kf, lambda: into(kf, z, x_out, p_out, native=native),
                            x_out, p_out, z,
                        )


if __name__ == "__main__":
    unittest.main()
