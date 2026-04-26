from pathlib import Path

import cv2
import numpy as np
from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.detector import FakeDetector
from pig_tracker.models import Tracklet, Video, VideoStatus
from pig_tracker.pipeline import VideoProcessor
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import SimpleIoUTracker


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    assert path.exists() and path.stat().st_size > 0


def test_process_video_creates_tracklet_records(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    settings = Settings(data_dir=tmp_path / "data")
    storage = LocalStorage(settings)
    video_path = tmp_path / "input.avi"
    make_video(video_path)

    with Session(engine) as session:
        video = Video(filename="input.avi", original_path=str(video_path))
        session.add(video)
        session.commit()
        session.refresh(video)

        processor = VideoProcessor(FakeDetector(), SimpleIoUTracker(), storage)
        processor.process(session, video.id)

        saved_video = session.get(Video, video.id)
        tracklets = session.exec(select(Tracklet)).all()

    assert saved_video is not None
    assert saved_video.status == VideoStatus.PROCESSED
    assert len(tracklets) == 1
    assert tracklets[0].start_frame == 0
    assert tracklets[0].end_frame == 2
