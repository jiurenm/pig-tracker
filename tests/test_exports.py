import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from sqlmodel import Session

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.exports import ExportService
from pig_tracker.models import Pig, Tracklet, Video
from pig_tracker.storage import LocalStorage


def write_trajectory(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "points": [
                    {
                        "frame_index": 0,
                        "track_id": 7,
                        "x1": 10.0,
                        "y1": 12.0,
                        "x2": 30.0,
                        "y2": 36.0,
                        "confidence": 0.9,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


def make_avi(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64))
    assert writer.isOpened()
    writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()
    assert path.exists() and path.stat().st_size > 0


def test_export_tracklets_csv(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))
    trajectory_path = tmp_path / "tracklet-7.json"
    write_trajectory(trajectory_path)

    with Session(engine) as session:
        video = Video(filename="pen-a.avi", original_path=str(tmp_path / "pen-a.avi"))
        session.add(video)
        session.commit()
        session.refresh(video)

        tracklet = Tracklet(
            video_id=video.id,
            short_track_id=7,
            start_frame=0,
            end_frame=0,
            trajectory_json_path=str(trajectory_path),
        )
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)

        csv_path = ExportService(storage).export_tracklets_csv(session, video.id)

    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))

    assert rows == [
        ["video_id", "tracklet_id", "short_track_id", "frame_index", "x1", "y1", "x2", "y2"],
        [str(video.id), str(tracklet.id), "7", "0", "10.0", "12.0", "30.0", "36.0"],
    ]


def test_export_annotated_video(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))
    video_path = tmp_path / "pen-a.avi"
    trajectory_path = tmp_path / "tracklet-7.json"
    make_avi(video_path)
    write_trajectory(trajectory_path)

    with Session(engine) as session:
        video = Video(filename="pen-a.avi", original_path=str(video_path))
        session.add(video)
        session.commit()
        session.refresh(video)

        session.add(
            Tracklet(
                video_id=video.id,
                short_track_id=7,
                start_frame=0,
                end_frame=0,
                trajectory_json_path=str(trajectory_path),
            )
        )
        session.commit()

        output_path = ExportService(storage).export_annotated_video(session, video.id)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_export_annotated_video_uses_confirmed_pig_name_labels(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))
    trajectory_path = tmp_path / "tracklet-7.json"
    write_trajectory(trajectory_path)

    with Session(engine) as session:
        video = Video(filename="pen-a.avi", original_path=str(tmp_path / "pen-a.avi"))
        pig = Pig(name="Pig_001")
        session.add(video)
        session.add(pig)
        session.commit()
        session.refresh(video)
        session.refresh(pig)

        tracklet = Tracklet(
            video_id=video.id,
            short_track_id=7,
            start_frame=0,
            end_frame=0,
            assigned_pig_id=pig.id,
            trajectory_json_path=str(trajectory_path),
        )
        session.add(tracklet)
        session.commit()

        labels = ExportService(storage)._labels_by_tracklet(session, video.id)

    assert labels[tracklet.id] == "Pig_001"


def test_export_tracklets_csv_raises_for_missing_trajectory_file(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))

    with Session(engine) as session:
        video = Video(filename="pen-a.avi", original_path=str(tmp_path / "pen-a.avi"))
        session.add(video)
        session.commit()
        session.refresh(video)

        session.add(
            Tracklet(
                video_id=video.id,
                short_track_id=7,
                start_frame=0,
                end_frame=0,
                trajectory_json_path=str(tmp_path / "missing.json"),
            )
        )
        session.commit()

        with pytest.raises(ValueError, match="trajectory file not found"):
            ExportService(storage).export_tracklets_csv(session, video.id)
