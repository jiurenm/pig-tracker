import csv
import json
from pathlib import Path
from typing import Any

import cv2
from sqlmodel import Session, select

from pig_tracker.models import Pig, Tracklet, Video
from pig_tracker.storage import LocalStorage


CSV_HEADER = ["video_id", "tracklet_id", "short_track_id", "frame_index", "x1", "y1", "x2", "y2"]


class ExportService:
    def __init__(self, storage: LocalStorage) -> None:
        self.storage = storage

    def export_tracklets_csv(self, session: Session, video_id: int) -> Path:
        path = self.storage.export_path(video_id, "tracklets.csv")
        tracklets = self._tracklets_for_video(session, video_id)

        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_HEADER)
            for tracklet in tracklets:
                if tracklet.trajectory_json_path is None:
                    continue

                for point in self._load_points(tracklet):
                    writer.writerow(
                        [
                            video_id,
                            tracklet.id,
                            tracklet.short_track_id,
                            point["frame_index"],
                            point["x1"],
                            point["y1"],
                            point["x2"],
                            point["y2"],
                        ]
                    )

        return path

    def export_annotated_video(self, session: Session, video_id: int) -> Path:
        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"video not found: {video_id}")

        capture = cv2.VideoCapture(video.original_path)
        writer = None
        try:
            if not capture.isOpened():
                raise ValueError(f"could not open video: {video.original_path}")

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = capture.get(cv2.CAP_PROP_FPS) or 5.0
            output_path = self.storage.export_path(video_id, "annotated.mp4")
            writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )
            if not writer.isOpened():
                raise ValueError(f"could not create annotated video: {output_path}")

            points_by_frame = self._points_by_frame(session, video_id)
            labels_by_tracklet = self._labels_by_tracklet(session, video_id)
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                for tracklet_id, short_track_id, point in points_by_frame.get(frame_index, []):
                    x1 = int(round(float(point["x1"])))
                    y1 = int(round(float(point["y1"])))
                    x2 = int(round(float(point["x2"])))
                    y2 = int(round(float(point["y2"])))
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame,
                        labels_by_tracklet.get(tracklet_id, f"Track {short_track_id}"),
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                writer.write(frame)
                frame_index += 1

            return output_path
        finally:
            capture.release()
            if writer is not None:
                writer.release()

    def _tracklets_for_video(self, session: Session, video_id: int) -> list[Tracklet]:
        return list(
            session.exec(
                select(Tracklet)
                .where(Tracklet.video_id == video_id)
                .order_by(Tracklet.short_track_id, Tracklet.id)
            )
        )

    def _labels_by_tracklet(self, session: Session, video_id: int) -> dict[int, str]:
        labels: dict[int, str] = {}
        for tracklet in self._tracklets_for_video(session, video_id):
            if tracklet.id is None or tracklet.assigned_pig_id is None:
                continue

            pig = session.get(Pig, tracklet.assigned_pig_id)
            if pig is not None:
                labels[tracklet.id] = pig.name

        return labels

    def _points_by_frame(self, session: Session, video_id: int) -> dict[int, list[tuple[int, int, dict[str, Any]]]]:
        points_by_frame: dict[int, list[tuple[int, int, dict[str, Any]]]] = {}
        for tracklet in self._tracklets_for_video(session, video_id):
            if tracklet.id is None or tracklet.trajectory_json_path is None:
                continue

            for point in self._load_points(tracklet):
                frame_index = int(point["frame_index"])
                points_by_frame.setdefault(frame_index, []).append((tracklet.id, tracklet.short_track_id, point))

        return points_by_frame

    def _load_points(self, tracklet: Tracklet) -> list[dict[str, Any]]:
        if tracklet.trajectory_json_path is None:
            return []

        path = Path(tracklet.trajectory_json_path)
        if not path.exists():
            raise ValueError(f"trajectory file not found: {path}")

        payload = json.loads(path.read_text(encoding="utf-8"))
        points = payload.get("points", [])
        if not isinstance(points, list):
            raise ValueError(f"trajectory points must be a list: {path}")

        return points
