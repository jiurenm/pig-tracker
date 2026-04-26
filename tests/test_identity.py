from pathlib import Path

import numpy as np
import pytest
from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.domain import ReviewStatus
from pig_tracker.identity import IdentityService, register_reid_model
from pig_tracker.models import Pig, ReIDModelVersion, Tracklet, Video
from pig_tracker.storage import LocalStorage


def make_storage(tmp_path: Path) -> LocalStorage:
    return LocalStorage(Settings(data_dir=tmp_path / "data"))


def make_session(tmp_path: Path) -> Session:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    return Session(engine)


def add_tracklet(session: Session) -> Tracklet:
    video = Video(filename="pen-a.avi", original_path="/tmp/pen-a.avi")
    session.add(video)
    session.commit()
    session.refresh(video)

    tracklet = Tracklet(video_id=video.id, short_track_id=7, start_frame=10, end_frame=42)
    session.add(tracklet)
    session.commit()
    session.refresh(tracklet)
    return tracklet


def test_confirm_tracklet_creates_pig_when_needed(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)

    with make_session(tmp_path) as session:
        tracklet = add_tracklet(session)

        confirmed = IdentityService(storage).confirm_tracklet(session, tracklet.id, "Pig_001")

        pig = session.exec(select(Pig).where(Pig.name == "Pig_001")).one()
        assert confirmed.review_status == ReviewStatus.CONFIRMED
        assert confirmed.assigned_pig_id == pig.id
        assert pig.name == "Pig_001"


def test_reject_tracklet_marks_review_rejected(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)

    with make_session(tmp_path) as session:
        tracklet = add_tracklet(session)

        rejected = IdentityService(storage).reject_tracklet(session, tracklet.id)

        assert rejected.review_status == ReviewStatus.REJECTED


def test_register_reid_model_version(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)

    with make_session(tmp_path) as session:
        model = IdentityService(storage).register_reid_model(session, version="reid-001", sample_count=12)

        saved = session.exec(select(ReIDModelVersion)).one()
        assert saved.version == "reid-001"
        assert saved.training_sample_count == 12
        assert saved.artifact_path == model.artifact_path
        assert Path(saved.artifact_path).exists()
        assert Path(saved.artifact_path).read_text(encoding="utf-8")


def test_duplicate_reid_version_does_not_overwrite_artifact(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)

    with make_session(tmp_path) as session:
        service = IdentityService(storage)
        first = service.register_reid_model(session, version="reid-001", sample_count=12)
        original_text = Path(first.artifact_path).read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="already exists"):
            service.register_reid_model(session, version="reid-001", sample_count=99)

        assert Path(first.artifact_path).read_text(encoding="utf-8") == original_text
        assert session.exec(select(ReIDModelVersion)).one().training_sample_count == 12


def test_reid_version_rejects_existing_artifact_path(tmp_path: Path) -> None:
    storage = make_storage(tmp_path)

    with make_session(tmp_path) as session:
        service = IdentityService(storage)
        first = service.register_reid_model(session, version="reid-001", sample_count=12)
        original_text = Path(first.artifact_path).read_text(encoding="utf-8")

        with pytest.raises(ValueError, match="artifact already exists"):
            service.register_reid_model(session, version="nested/reid-001", sample_count=99)

        assert Path(first.artifact_path).read_text(encoding="utf-8") == original_text


def test_match_embedding_respects_threshold_and_ambiguity(tmp_path: Path) -> None:
    service = IdentityService(make_storage(tmp_path), match_threshold=0.78, ambiguity_margin=0.05)

    confident = service.match_embedding(
        np.array([1.0, 0.0]),
        {
            1: np.array([1.0, 0.0]),
            2: np.array([0.0, 1.0]),
        },
    )
    below_threshold = service.match_embedding(
        np.array([1.0, 0.0]),
        {1: np.array([0.0, 1.0])},
    )
    ambiguous = service.match_embedding(
        np.array([1.0, 0.0]),
        {
            1: np.array([1.0, 0.0]),
            2: np.array([0.999, 0.001]),
        },
    )

    assert confident is not None
    assert confident.pig_id == 1
    assert confident.score == pytest.approx(1.0)
    assert confident.ambiguous is False
    assert below_threshold is None
    assert ambiguous is not None
    assert ambiguous.pig_id == 1
    assert ambiguous.ambiguous is True


def test_match_embedding_rejects_empty_bank_and_non_finite_scores(tmp_path: Path) -> None:
    service = IdentityService(make_storage(tmp_path), match_threshold=0.0)

    assert service.match_embedding(np.array([1.0, 0.0]), {}) is None
    assert service.match_embedding(np.array([1.0, 0.0]), {1: np.array([0.0, 1.0])}) is None
    assert service.match_embedding(np.array([np.nan, 0.0]), {1: np.array([1.0, 0.0])}) is None
    assert service.match_embedding(np.array([1.0, 0.0]), {1: np.array([np.nan, 0.0])}) is None
