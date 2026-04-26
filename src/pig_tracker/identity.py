import json
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session, select

from pig_tracker.domain import ReviewStatus
from pig_tracker.models import Pig, ReIDModelVersion, Tracklet
from pig_tracker.storage import LocalStorage


@dataclass(frozen=True)
class IdentityMatch:
    pig_id: int
    score: float
    ambiguous: bool


class IdentityService:
    def __init__(
        self,
        storage: LocalStorage,
        match_threshold: float = 0.78,
        ambiguity_margin: float = 0.05,
    ) -> None:
        self.storage = storage
        self.match_threshold = match_threshold
        self.ambiguity_margin = ambiguity_margin

    def confirm_tracklet(self, session: Session, tracklet_id: int, pig_name: str) -> Tracklet:
        clean_name = _require_non_empty(pig_name, "pig_name")
        tracklet = _get_tracklet(session, tracklet_id)
        pig = session.exec(select(Pig).where(Pig.name == clean_name)).first()
        if pig is None:
            pig = Pig(name=clean_name)
            session.add(pig)
            session.flush()

        tracklet.assigned_pig_id = pig.id
        tracklet.review_status = ReviewStatus.CONFIRMED
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)
        return tracklet

    def reject_tracklet(self, session: Session, tracklet_id: int) -> Tracklet:
        tracklet = _get_tracklet(session, tracklet_id)
        tracklet.review_status = ReviewStatus.REJECTED
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)
        return tracklet

    def match_embedding(
        self,
        embedding: Sequence[float] | np.ndarray,
        feature_bank: Mapping[int, Sequence[float] | np.ndarray],
    ) -> IdentityMatch | None:
        scores = [
            (pig_id, _cosine_similarity(embedding, candidate))
            for pig_id, candidate in feature_bank.items()
        ]
        scores = [(pig_id, score) for pig_id, score in scores if np.isfinite(score) and score > 0.0]
        if not scores:
            return None

        scores.sort(key=lambda item: item[1], reverse=True)
        best_pig_id, best_score = scores[0]
        if best_score < self.match_threshold:
            return None

        second_score = scores[1][1] if len(scores) > 1 else float("-inf")
        return IdentityMatch(
            pig_id=best_pig_id,
            score=best_score,
            ambiguous=(best_score - second_score) < self.ambiguity_margin,
        )

    def register_reid_model(self, session: Session, version: str, sample_count: int) -> ReIDModelVersion:
        clean_version = _require_non_empty(version, "version")
        existing = session.exec(select(ReIDModelVersion).where(ReIDModelVersion.version == clean_version)).first()
        if existing is not None:
            raise ValueError(f"reid model version already exists: {clean_version}")

        artifact_path = self.storage.model_artifact_path(clean_version)
        if artifact_path.exists():
            raise ValueError(f"reid model artifact already exists: {artifact_path}")

        model = ReIDModelVersion(
            version=clean_version,
            artifact_path=str(artifact_path),
            training_sample_count=sample_count,
        )
        session.add(model)
        try:
            session.commit()
        except SQLAlchemyError:
            session.rollback()
            raise

        artifact_path.write_text(
            json.dumps(
                {
                    "version": clean_version,
                    "training_sample_count": sample_count,
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        session.refresh(model)
        return model


def register_reid_model(
    session: Session,
    storage: LocalStorage,
    version: str,
    sample_count: int,
) -> ReIDModelVersion:
    return IdentityService(storage).register_reid_model(session, version, sample_count)


def _get_tracklet(session: Session, tracklet_id: int) -> Tracklet:
    tracklet = session.get(Tracklet, tracklet_id)
    if tracklet is None:
        raise ValueError(f"tracklet not found: {tracklet_id}")
    return tracklet


def _require_non_empty(value: str, label: str) -> str:
    clean_value = value.strip()
    if not clean_value:
        raise ValueError(f"{label} must not be empty")
    return clean_value


def _cosine_similarity(first: Sequence[float] | np.ndarray, second: Sequence[float] | np.ndarray) -> float:
    first_vector = np.asarray(first, dtype=float)
    second_vector = np.asarray(second, dtype=float)
    denominator = np.linalg.norm(first_vector) * np.linalg.norm(second_vector)
    if not np.isfinite(denominator) or denominator == 0:
        return 0.0
    score = float(np.dot(first_vector, second_vector) / denominator)
    return score if np.isfinite(score) else float("nan")
