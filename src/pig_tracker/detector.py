from typing import Protocol

import numpy as np

from pig_tracker.domain import Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        """Return detections for one video frame."""


class FakeDetector:
    def __init__(self, detections: list[Detection] | None = None) -> None:
        self._detections = detections

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        if self._detections is None:
            height, width = frame.shape[:2]
            return [
                Detection(
                    frame_index=frame_index,
                    x1=width * 0.25,
                    y1=height * 0.25,
                    x2=width * 0.75,
                    y2=height * 0.75,
                    confidence=0.9,
                    class_id=0,
                )
            ]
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
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.35,
        class_ids: set[int] | None = None,
    ) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_path)
        self._confidence_threshold = confidence_threshold
        self._class_ids = class_ids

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
            if self._class_ids is not None and class_id_value not in self._class_ids:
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
