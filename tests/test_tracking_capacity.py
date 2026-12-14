"""Capacity checks happen before oversized conversion or metadata allocation."""

import unittest

import numpy as np

from filterpy_rust import MultiObjectTracker, _core


BOX = [[0.0, 0.0, 10.0, 10.0]]


class SizedConversionBomb:
    def __init__(self, length):
        self.length = length

    def __len__(self):
        return self.length

    def __array__(self, dtype=None, copy=None):
        raise AssertionError("oversized input was converted to an array")

    def __iter__(self):
        raise AssertionError("oversized input was iterated")

    def __getitem__(self, index):
        raise AssertionError("oversized input was indexed")


class UntouchedMetadata:
    def __len__(self):
        raise AssertionError("metadata length was inspected before the box capacity check")

    def __array__(self, dtype=None, copy=None):
        raise AssertionError("metadata was converted before the box capacity check")

    def __iter__(self):
        raise AssertionError("metadata was iterated before the box capacity check")

    def __getitem__(self, index):
        raise AssertionError("metadata was indexed before the box capacity check")


class UnsizedArrayLike:
    def __init__(self):
        self.conversions = 0

    def __array__(self, dtype=None, copy=None):
        self.conversions += 1
        return np.array(BOX * 2, dtype=dtype)


class MisreportedArrayLike(UnsizedArrayLike):
    def __len__(self):
        return 1


class TrackingCapacityTests(unittest.TestCase):
    def make_public_pair(self):
        tracker = MultiObjectTracker(max_tracks=2, max_detections=1)
        control = MultiObjectTracker(max_tracks=2, max_detections=1)
        self.assertEqual(tracker.update(0.0, BOX), control.update(0.0, BOX))
        return tracker, control

    def assert_public_retry_unchanged(self, tracker, control):
        # The same timestamp must remain usable and produce the same state,
        # hit count, confidence and IDs as an untouched control instance.
        self.assertEqual(tracker.update(0.1, BOX), control.update(0.1, BOX))

    def test_sized_oversized_boxes_are_rejected_without_conversion(self):
        tracker, control = self.make_public_pair()
        for metadata in ({}, {"scores": UntouchedMetadata(), "class_ids": UntouchedMetadata()}):
            with self.subTest(metadata=bool(metadata)):
                with self.assertRaisesRegex(ValueError, "detections capacity 1"):
                    tracker.update(0.1, SizedConversionBomb(2), **metadata)
        self.assert_public_retry_unchanged(tracker, control)

    def test_converted_row_count_is_checked_before_metadata(self):
        tracker, control = self.make_public_pair()
        for boxes in (UnsizedArrayLike(), MisreportedArrayLike()):
            with self.subTest(array_like=type(boxes).__name__):
                with self.assertRaisesRegex(ValueError, "detections capacity 1"):
                    tracker.update(0.1, boxes, scores=UntouchedMetadata(),
                                   class_ids=UntouchedMetadata())
                self.assertEqual(boxes.conversions, 1)
        self.assert_public_retry_unchanged(tracker, control)

    def test_metadata_lengths_and_iterator_consumption_are_bounded(self):
        tracker, control = self.make_public_pair()
        with self.assertRaisesRegex(ValueError, "scores must have shape"):
            tracker.update(0.1, BOX, scores=SizedConversionBomb(1000000))
        with self.assertRaisesRegex(ValueError, "class_ids must have length"):
            tracker.update(0.1, BOX, class_ids=SizedConversionBomb(1000000))
        consumed = []

        def too_many_ids():
            for index in range(1000):
                consumed.append(index)
                yield None

        with self.assertRaisesRegex(ValueError, "class_ids must have length"):
            tracker.update(0.1, BOX, class_ids=too_many_ids())
        self.assertEqual(consumed, [0, 1])
        self.assert_public_retry_unchanged(tracker, control)

    def test_private_binding_checks_capacity_before_metadata_extraction(self):
        tracker = _core._MultiObjectTracker(max_tracks=2, max_detections=1)
        control = _core._MultiObjectTracker(max_tracks=2, max_detections=1)
        box = np.array(BOX, dtype=np.float64)
        self.assertEqual(tracker.update(0.0, box, [1.0], [None]),
                         control.update(0.0, box, [1.0], [None]))
        with self.assertRaisesRegex(ValueError, "detections capacity 1"):
            tracker.update(0.1, np.array(BOX * 2, dtype=np.float64),
                           UntouchedMetadata(), UntouchedMetadata())
        with self.assertRaisesRegex(ValueError, "must have length N"):
            tracker.update(0.1, box, SizedConversionBomb(1000000), UntouchedMetadata())
        self.assertEqual(tracker.update(0.1, box, [1.0], [None]),
                         control.update(0.1, box, [1.0], [None]))


if __name__ == "__main__":
    unittest.main()
