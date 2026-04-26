from datetime import datetime, timezone
from enum import StrEnum

from sqlalchemy import Column, Enum as SQLAlchemyEnum
from sqlmodel import Field, SQLModel

from pig_tracker.domain import ReviewStatus, TrackletQuality


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def enum_column(enum_type: type[StrEnum]) -> Column:
    return Column(
        SQLAlchemyEnum(
            enum_type,
            values_callable=lambda values: [item.value for item in values],
            native_enum=False,
        ),
        nullable=False,
    )


class VideoStatus(StrEnum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Video(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    filename: str
    original_path: str
    status: VideoStatus = Field(default=VideoStatus.UPLOADED, sa_column=enum_column(VideoStatus))
    frame_rate: float | None = None
    frame_count: int | None = None
    width: int | None = None
    height: int | None = None
    created_at: datetime = Field(default_factory=utc_now)


class Pig(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    name: str = Field(index=True, unique=True)
    created_at: datetime = Field(default_factory=utc_now)


class Tracklet(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(index=True, foreign_key="video.id")
    short_track_id: int
    start_frame: int
    end_frame: int
    quality: TrackletQuality = Field(default=TrackletQuality.GOOD, sa_column=enum_column(TrackletQuality))
    review_status: ReviewStatus = Field(default=ReviewStatus.PENDING, sa_column=enum_column(ReviewStatus))
    assigned_pig_id: int | None = Field(default=None, foreign_key="pig.id")
    representative_crop_path: str | None = None
    trajectory_json_path: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ProcessingJob(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(index=True, foreign_key="video.id")
    status: JobStatus = Field(default=JobStatus.QUEUED, sa_column=enum_column(JobStatus))
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ReIDModelVersion(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    version: str = Field(index=True, unique=True)
    artifact_path: str
    training_sample_count: int
    created_at: datetime = Field(default_factory=utc_now)
