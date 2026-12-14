"""Public import compatibility during the Covryn naming transition."""
from importlib import import_module
import pickle
import unittest

import covryn
import filterpy_rust


class CovrynNamespaceTests(unittest.TestCase):
    def test_public_exports_and_submodules_keep_identity(self):
        self.assertEqual(covryn.__version__, filterpy_rust.__version__)
        self.assertEqual(covryn.__all__, filterpy_rust.__all__)
        for name in filterpy_rust.__all__:
            with self.subTest(name=name):
                self.assertIs(getattr(covryn, name), getattr(filterpy_rust, name))
        for suffix in ("common", "kalman", "streaming", "tracking", "sensor"):
            preferred = import_module(f"covryn.{suffix}")
            existing = import_module(f"filterpy_rust.{suffix}")
            expected = {
                name for name in filterpy_rust.__all__
                if getattr(existing, name, None) is getattr(filterpy_rust, name)
            }
            with self.subTest(submodule=suffix):
                self.assertEqual(set(preferred.__all__), expected)
                for name in expected:
                    self.assertIs(getattr(preferred, name), getattr(existing, name))

    def test_mixed_namespaces_share_tracking_types(self):
        for tracker_api, config_api in ((covryn, filterpy_rust), (filterpy_rust, covryn)):
            with self.subTest(tracker_namespace=tracker_api.__name__):
                tracker = tracker_api.MultiObjectTracker(
                    max_tracks=2, max_detections=2, min_hits=1,
                    two_stage=config_api.TwoStageConfig(),
                )
                first = tracker.update(0.0, [[0, 0, 2, 2]], scores=[0.9])
                second = tracker.update(0.1, [[0, 0, 2, 2]], scores=[0.35])
                self.assertIsInstance(second[0], config_api.TrackedObject)
                self.assertEqual(second[0].id, first[0].id)
                self.assertTrue(second[0].observed)
                decisions = tracker.diagnostics()
                self.assertEqual(decisions.low_confidence_matches, 1)
                self.assertIsInstance(decisions, config_api.AssociationDiagnostics)

    def test_streaming_results_keep_existing_pickle_path(self):
        estimator = covryn.StreamingKalmanFilter(
            x=[2.0], P=[[3.0]], F=[[1.0]], Q=[[0.1]], H=[[1.0]], R=[[1.0]],
        )
        outcome = estimator.update(None)
        self.assertEqual(type(outcome).__module__, "filterpy_rust.streaming")
        restored = pickle.loads(pickle.dumps(outcome))
        self.assertIsInstance(restored, covryn.UpdateResult)
        self.assertIsInstance(restored, filterpy_rust.UpdateResult)
        self.assertEqual(restored, outcome)


if __name__ == "__main__":
    unittest.main()
