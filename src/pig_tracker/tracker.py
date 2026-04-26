from typing import Protocol

import numpy as np

from pig_tracker.domain import Detection, TrackPoint


class Tracker(Protocol):
    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        """Assign stable track IDs to detections in one frame."""


def iou(first: Detection | TrackPoint, second: Detection | TrackPoint) -> float:
    x1 = max(first.x1, second.x1)
    y1 = max(first.y1, second.y1)
    x2 = min(first.x2, second.x2)
    y2 = min(first.y2, second.y2)

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)
    intersection_area = intersection_width * intersection_height
    if intersection_area == 0:
        return 0.0

    first_area = max(0.0, first.x2 - first.x1) * max(0.0, first.y2 - first.y1)
    second_area = max(0.0, second.x2 - second.x1) * max(0.0, second.y2 - second.y1)
    union_area = first_area + second_area - intersection_area
    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


class SimpleIoUTracker:
    def __init__(self, iou_threshold: float = 0.3) -> None:
        self._iou_threshold = iou_threshold
        self._next_track_id = 1
        self._active_tracks: dict[int, TrackPoint] = {}

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        del frame

        assigned_track_ids: set[int] = set()
        track_points: list[TrackPoint] = []

        for detection in detections:
            track_id = self._match_track(detection, assigned_track_ids)
            if track_id is None:
                track_id = self._next_track_id
                self._next_track_id += 1

            assigned_track_ids.add(track_id)
            track_points.append(
                TrackPoint(
                    frame_index=detection.frame_index,
                    track_id=track_id,
                    x1=detection.x1,
                    y1=detection.y1,
                    x2=detection.x2,
                    y2=detection.y2,
                    confidence=detection.confidence,
                )
            )

        self._active_tracks = {track_point.track_id: track_point for track_point in track_points}
        return track_points

    def _match_track(self, detection: Detection, assigned_track_ids: set[int]) -> int | None:
        best_track_id: int | None = None
        best_iou = self._iou_threshold

        for track_id in sorted(self._active_tracks):
            if track_id in assigned_track_ids:
                continue

            overlap = iou(self._active_tracks[track_id], detection)
            if overlap > best_iou:
                best_track_id = track_id
                best_iou = overlap

        return best_track_id


class BoTSORTTracker:
    def __init__(
        self,
        model_path: str | None = None,
        *,
        confidence_threshold: float = 0.25,
        fallback: Tracker | None = None,
    ) -> None:
        self._confidence_threshold = confidence_threshold
        self._fallback = fallback
        self._model = None

        if model_path is None:
            self._fallback = fallback or SimpleIoUTracker()
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            self._fallback = fallback or SimpleIoUTracker()
            return

        self._model = YOLO(model_path)

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        if self._fallback is not None or self._model is None:
            return (self._fallback or SimpleIoUTracker()).update(frame, detections)
        if not detections:
            return []

        results = self._model.track(frame, persist=True, tracker="botsort.yaml", verbose=False)
        if not results:
            return []

        boxes = getattr(results[0], "boxes", None)
        if boxes is None or getattr(boxes, "id", None) is None:
            return []

        frame_index = detections[0].frame_index
        track_points: list[TrackPoint] = []
        for xyxy, confidence, track_id in zip(
            _to_list(boxes.xyxy),
            _to_list(boxes.conf),
            _to_list(boxes.id),
            strict=False,
        ):
            confidence_value = float(confidence)
            if confidence_value < self._confidence_threshold:
                continue

            x1, y1, x2, y2 = xyxy
            track_points.append(
                TrackPoint(
                    frame_index=frame_index,
                    track_id=int(track_id),
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    confidence=confidence_value,
                )
            )

        return track_points


def _to_list(values: object) -> list:
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "tolist"):
        return values.tolist()
    return list(values)  # type: ignore[arg-type]
