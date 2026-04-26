import json
from dataclasses import asdict
from pathlib import Path

import cv2
from sqlmodel import Session

from pig_tracker.detector import Detector
from pig_tracker.models import Tracklet, Video, VideoStatus
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import Tracker
from pig_tracker.tracklets import TrackletCandidate, group_tracklets


class VideoProcessor:
    def __init__(self, detector: Detector, tracker: Tracker, storage: LocalStorage) -> None:
        self.detector = detector
        self.tracker = tracker
        self.storage = storage

    def process(self, session: Session, video_id: int) -> None:
        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"video not found: {video_id}")
        if video.id is None:
            raise ValueError("video must be persisted before processing")

        video.status = VideoStatus.PROCESSING
        session.add(video)
        session.commit()

        capture = cv2.VideoCapture(video.original_path)
        try:
            if not capture.isOpened():
                video.status = VideoStatus.FAILED
                session.add(video)
                session.commit()
                raise ValueError(f"could not open video: {video.original_path}")

            frame_points = []
            frame_index = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                detections = self.detector.detect(frame, frame_index)
                frame_points.extend(self.tracker.update(frame, detections))
                frame_index += 1

            video.frame_count = frame_index
            for candidate in group_tracklets(frame_points):
                trajectory_path = self._write_trajectory(video.id, candidate)
                session.add(
                    Tracklet(
                        video_id=video.id,
                        short_track_id=candidate.short_track_id,
                        start_frame=candidate.start_frame,
                        end_frame=candidate.end_frame,
                        quality=candidate.quality,
                        trajectory_json_path=str(trajectory_path),
                    )
                )

            video.status = VideoStatus.PROCESSED
            session.add(video)
            session.commit()
        finally:
            capture.release()

    def _write_trajectory(self, video_id: int, candidate: TrackletCandidate) -> Path:
        path = self.storage.export_path(video_id, f"tracklet-{candidate.short_track_id}.json")
        payload = {
            "short_track_id": candidate.short_track_id,
            "start_frame": candidate.start_frame,
            "end_frame": candidate.end_frame,
            "quality": candidate.quality.value,
            "points": [asdict(point) for point in candidate.points],
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return path
