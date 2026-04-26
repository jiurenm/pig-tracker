import numpy as np

from pig_tracker.detector import FakeDetector
from pig_tracker.tracker import SimpleIoUTracker


def test_fake_detector_returns_configured_detections() -> None:
    detector = FakeDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.detect(frame, frame_index=5)

    assert len(detections) == 1
    assert detections[0].frame_index == 5
    assert detections[0].confidence == 0.9


def test_simple_tracker_keeps_id_for_overlapping_box() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.2)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    first = tracker.update(frame, FakeDetector().detect(frame, frame_index=0))
    second = tracker.update(frame, FakeDetector().detect(frame, frame_index=1))

    assert first[0].track_id == second[0].track_id
