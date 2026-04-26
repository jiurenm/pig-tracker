import numpy as np

from pig_tracker.detector import FakeDetector, YOLOv8Detector
from pig_tracker.tracker import BoTSORTTracker, SimpleIoUTracker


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


def test_yolov8_detector_defaults_to_all_classes_and_configured_confidence(monkeypatch) -> None:
    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

    monkeypatch.setitem(__import__("sys").modules, "ultralytics", type("Module", (), {"YOLO": FakeYOLO}))

    detector = YOLOv8Detector("model.pt")

    assert detector._confidence_threshold == 0.35
    assert detector._class_ids is None


def test_yolov8_detector_parses_all_classes_and_filters_by_confidence(monkeypatch) -> None:
    class FakeBoxes:
        xyxy = [[1, 2, 30, 40], [5, 6, 20, 24], [7, 8, 18, 20]]
        conf = [0.8, 0.2, 0.9]
        cls = [0, 0, 1]

    class FakeResult:
        boxes = FakeBoxes()

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def __call__(self, frame: np.ndarray, verbose: bool = False) -> list[FakeResult]:
            assert verbose is False
            return [FakeResult()]

    monkeypatch.setitem(__import__("sys").modules, "ultralytics", type("Module", (), {"YOLO": FakeYOLO}))

    detector = YOLOv8Detector("model.pt")
    detections = detector.detect(np.zeros((50, 50, 3), dtype=np.uint8), frame_index=9)

    assert len(detections) == 2
    assert detections[0].frame_index == 9
    assert detections[0].x1 == 1
    assert detections[0].confidence == 0.8
    assert detections[0].class_id == 0
    assert detections[1].x1 == 7
    assert detections[1].confidence == 0.9
    assert detections[1].class_id == 1


def test_yolov8_detector_can_filter_to_configured_classes(monkeypatch) -> None:
    class FakeBoxes:
        xyxy = [[1, 2, 30, 40], [7, 8, 18, 20]]
        conf = [0.8, 0.9]
        cls = [0, 1]

    class FakeResult:
        boxes = FakeBoxes()

    class FakeYOLO:
        def __init__(self, model_path: str) -> None:
            self.model_path = model_path

        def __call__(self, frame: np.ndarray, verbose: bool = False) -> list[FakeResult]:
            return [FakeResult()]

    monkeypatch.setitem(__import__("sys").modules, "ultralytics", type("Module", (), {"YOLO": FakeYOLO}))

    detector = YOLOv8Detector("model.pt", class_ids={1})
    detections = detector.detect(np.zeros((50, 50, 3), dtype=np.uint8), frame_index=9)

    assert len(detections) == 1
    assert detections[0].class_id == 1


def test_simple_tracker_keeps_id_for_overlapping_box() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.2)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    first = tracker.update(frame, FakeDetector().detect(frame, frame_index=0))
    second = tracker.update(frame, FakeDetector().detect(frame, frame_index=1))

    assert first[0].track_id == second[0].track_id


def test_botsort_tracker_does_not_emit_model_tracks_without_frame_context() -> None:
    class FakeBoxes:
        xyxy = [[1, 2, 30, 40]]
        conf = [0.9]
        id = [12]

    class FakeResult:
        boxes = FakeBoxes()

    class FakeModel:
        def track(self, frame: np.ndarray, persist: bool, tracker: str, verbose: bool) -> list[FakeResult]:
            return [FakeResult()]

    tracker = BoTSORTTracker()
    tracker._fallback = None
    tracker._model = FakeModel()

    points = tracker.update(np.zeros((50, 50, 3), dtype=np.uint8), [])

    assert points == []
