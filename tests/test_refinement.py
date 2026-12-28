"""Independent numerical and streaming checks for the replay smoother."""

import unittest

import numpy as np

from covryn.refinement import refine_frames


SIZE = (640, 480)
BOX = (20., 30., 120., 110.)


def replay(stream, **kwargs):
    return refine_frames(stream, fps=25, profile="dense", frame_size=SIZE, **kwargs)


def observation(t, filtered=BOX, measured=BOX):
    return t / 25, {7: (filtered, measured)}, t


def reference_model(accel, jitter, size):
    # Independent full-matrix filter and Rauch-Tung-Striebel backward pass
    # on [horizontal center, velocity, width]. Warm up at rest.
    f = np.array([[1., 1., 0.], [0., 1., 0.], [0., 0., 1.]])
    h = np.eye(3)[[0, 2]]
    q = np.array([[jitter + accel / 3, accel / 2, 0.],
                  [accel / 2, accel, 0.], [0., 0., size]])
    p = np.eye(3)
    x = np.array([200., 0., 80.])

    def box(cx, w):
        return (cx - w / 2, 100., cx + w / 2, 160.)

    history, frames = [], []
    for step, z in enumerate([(200., 80.)] * 400 + [(201., 81.), (199., 82.), (202., 79.), (203., 80.)]):
        prior = f @ p @ f.T + q
        k = prior @ h.T @ np.linalg.inv(h @ prior @ h.T + np.eye(2))
        x = f @ x + k @ (z - h @ f @ x)
        p = (np.eye(3) - k @ h) @ prior
        if step >= 399:
            history.append((x, p))
            frames.append(observation(step, box(*h.dot(x)), box(*z)))

    smoothed = history[-1][0]
    for x, p in reversed(history[:-1]):
        gain = p @ f.T @ np.linalg.inv(f @ p @ f.T + q)
        smoothed = x + gain @ (smoothed - f @ x)
    return frames, box(*h.dot(smoothed))


class RefinementTests(unittest.TestCase):
    def test_nominal_small_residuals_agree_with_full_matrix_smoother(self):
        for profile, noise in [("dense", (.0001, .04, .1)), ("shared_motion", (.002, .1, .5))]:
            with self.subTest(profile=profile):
                stream, expected = reference_model(*noise)
                _, boxes = next(refine_frames(stream, fps=25, profile=profile, frame_size=SIZE))
                self.assertEqual(boxes[7][1], 4)
                np.testing.assert_allclose(boxes[7][0], expected, atol=1e-8, rtol=0.)

    def test_streaming_four_frame_bound_and_tail(self):
        seen = []

        def inputs():
            for i in range(7):
                seen.append(i)
                yield observation(i, measured=BOX if i < 5 else (50., 30., 150., 110.))

        outputs = replay(inputs())
        self.assertEqual(next(outputs), (0, {7: (BOX, 4)}))
        self.assertEqual(seen, list(range(5)))
        rows = list(outputs)
        self.assertEqual([i for i, _ in rows], list(range(1, 7)))
        self.assertEqual([boxes[7][1] for _, boxes in rows], [4, 4, 3, 2, 1, 0])
        self.assertEqual(rows[-1][1][7][0], BOX)

    def test_clipping_limits_effect_of_large_future_outlier(self):
        def first(dx):
            return next(replay([observation(0), observation(1, measured=(20+dx, 30, 120+dx, 110))]))[1][7]
        self.assertEqual(first(400), first(12))
        self.assertGreater(first(12)[0][0], first(1)[0][0])

    def test_either_box_at_any_edge_stops_correction_in_both_directions(self):
        for edge in [(0, 1, 10, 11), (10, -1, 20, 8), (600, 1, 640, 10), (30, 10, 40, 481)]:
            for filtered, measured in [(edge, BOX), (BOX, edge)]:
                rows = list(replay([observation(0), observation(1, filtered, measured),
                                    observation(2), observation(3)]))
                self.assertEqual(rows[0][1][7], (BOX, 0))
                self.assertEqual(rows[1][1][7], (filtered, 0))
                self.assertEqual(rows[2][1][7], (BOX, 1))

    def test_cadence_breaks_and_empty_frames(self):
        self.assertEqual(list(replay([])), [])
        rows = list(replay([observation(0), observation(1), observation(3), (.16, {}, 4),
                            observation(5), observation(5.25)]))
        self.assertEqual([mapping.get(7, (None, None))[1] for _, mapping in rows],
                         [1, 0, 0, None, 0, 0])

    def test_unsupported_or_malformed_inputs(self):
        settings = dict(fps=25, profile="dense", frame_size=SIZE)
        for change in [dict(profile="other"), dict(fps=0), dict(fps=float("nan")), dict(frame_size=(0, 80))]:
            with self.assertRaises(ValueError):
                list(refine_frames([], **{**settings, **change}))
        for frame in [observation(0), observation(-1), observation(float("inf")),
                      observation(1, measured=(1, 2, 1, 3)), observation(1, (0, 0, float("nan"), 2))]:
            with self.assertRaises(ValueError):
                list(replay([observation(0), frame]))
