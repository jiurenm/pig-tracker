from typing import Protocol

import numpy as np

from pig_tracker.domain import Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        """Return detections for one video frame."""


class FakeDetector:
    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections or [
            Detection(frame_index=0, x1=10.0, y1=10.0, x2=50.0, y2=50.0, confidence=0.9, class_id=0)
        ]

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        return [
            Detection(
                frame_index=frame_index,
                x1=detection.x1,
                y1=detection.y1,
                x2=detection.x2,
                y2=detection.y2,
                confidence=detection.confidence,
                class_id=detection.class_id,
            )
            for detection in self._detections
        ]


class YOLOv8Detector:
    def __init__(self, model_path: str, confidence_threshold: float = 0.25, class_id: int | None = None) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        self._class_id = class_id

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        results = self._model(frame, verbose=False)
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None:
            return []

        detections: list[Detection] = []
        for xyxy, confidence, class_id in zip(
            _to_list(boxes.xyxy),
            _to_list(boxes.conf),
            _to_list(boxes.cls),
            strict=False,
        ):
            confidence_value = float(confidence)
            class_id_value = int(class_id)
            if confidence_value < self._confidence_threshold:
                continue
            if self._class_id is not None and class_id_value != self._class_id:
                continue

            x1, y1, x2, y2 = xyxy
            detections.append(
                Detection(
                    frame_index=frame_index,
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=confidence_value,
                    class_id=class_id_value,
                )
            )

        return detections


def _to_list(values: object) -> list:
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)  # type: ignore[arg-type]
