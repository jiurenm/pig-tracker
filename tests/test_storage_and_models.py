from pathlib import Path

import pytest
from sqlalchemy import text
from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.models import Tracklet, Video, VideoStatus
from pig_tracker.storage import LocalStorage


def test_create_video_and_tracklet_records(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)

    with Session(engine) as session:
        video = Video(filename="pen-a.avi", original_path="/tmp/pen-a.avi")
        session.add(video)
        session.commit()
        session.refresh(video)

        tracklet = Tracklet(video_id=video.id, short_track_id=7, start_frame=10, end_frame=42)
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)

        saved = session.exec(select(Video)).one()
        assert saved.status == VideoStatus.UPLOADED
        assert saved.created_at.tzinfo is None
        assert tracklet.video_id == saved.id


def test_enum_values_are_persisted_as_lowercase_strings(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)

    with Session(engine) as session:
        session.add(Video(filename="pen-a.avi", original_path="/tmp/pen-a.avi"))
        session.commit()
        raw_status = session.exec(text("select status from video")).one()[0]

    assert raw_status == "uploaded"


def test_local_storage_allocates_paths(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    storage = LocalStorage(settings)

    upload_path = storage.video_upload_path("abc123", "barn.avi")
    crop_path = storage.tracklet_crop_path("tracklet-1", 3)

    assert upload_path == tmp_path / "data" / "uploads" / "abc123" / "barn.avi"
    assert crop_path == tmp_path / "data" / "crops" / "tracklet-1" / "000003.jpg"
    assert crop_path.parent.exists()


def test_local_storage_rejects_empty_path_components(tmp_path: Path) -> None:
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))

    with pytest.raises(ValueError, match="filename"):
        storage.video_upload_path("abc123", "")


def test_local_storage_keeps_untrusted_names_under_roots(tmp_path: Path) -> None:
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))

    upload_path = storage.video_upload_path("../abc123", "../barn.avi")
    crop_path = storage.tracklet_crop_path("../../tracklet-1", 3)
    model_path = storage.model_artifact_path("../reid-001")
    export_path = storage.export_path(1, "../../tracklets.csv")

    assert upload_path == tmp_path / "data" / "uploads" / "abc123" / "barn.avi"
    assert crop_path == tmp_path / "data" / "crops" / "tracklet-1" / "000003.jpg"
    assert model_path == tmp_path / "data" / "models" / "reid-001.json"
    assert export_path == tmp_path / "data" / "exports" / "1" / "tracklets.csv"
