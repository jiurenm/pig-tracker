import numpy as np

from pig_tracker.detector import FakeDetector
from pig_tracker.detector import YOLOv8Detector
from pig_tracker.tracker import SimpleIoUTracker


def test_fake_detector_returns_centered_default_detection() -> None:
    detector = FakeDetector()
    frame = np.zeros((80, 120, 3), dtype=np.uint8)

    detections = detector.detect(frame, frame_index=5)

    assert len(detections) == 1
    assert detections[0].frame_index == 5
    assert detections[0].x1 == 30
    assert detections[0].y1 == 20
    assert detections[0].x2 == 90
    assert detections[0].y2 == 60
    assert detections[0].confidence == 0.9


def test_yolov8_detector_defaults_to_pig_class_and_configured_confidence(monkeypatch) -> None:
    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

    monkeypatch.setitem(__import__("sys").modules, "ultralytics", type("Module", (), {"YOLO": FakeYOLO}))

    detector = YOLOv8Detector("model.pt")

    assert detector._confidence_threshold == 0.35
    assert detector._class_id == 0


def test_simple_tracker_keeps_id_for_overlapping_box() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.2)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    first = tracker.update(frame, FakeDetector().detect(frame, frame_index=0))
    second = tracker.update(frame, FakeDetector().detect(frame, frame_index=1))

    assert first[0].track_id == second[0].track_id
