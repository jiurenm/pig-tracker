# Pig Tracking System Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a first-phase offline pig tracking system with YOLOv8 detection, BoT-SORT tracking, reviewable tracklets, human identity binding, a versioned Pig ReID training hook, and annotated/CSV exports.

**Architecture:** Implement a Python FastAPI backend with a local SQLite database and local file storage. Keep ML components behind interfaces so YOLOv8, BoT-SORT, and ReID models can be replaced without rewriting API, persistence, or review workflows.

**Tech Stack:** Python 3.11+, FastAPI, SQLModel, SQLite, OpenCV, Ultralytics YOLOv8, pytest, httpx, Jinja2 templates, local filesystem storage.

**Input Video Format:** The first implementation must accept AVI uploads as the primary user format. Tests may still use MP4 when OpenCV codec support is more portable, but API, storage, and documentation must not restrict uploads to MP4.

---

## File Structure

- `pyproject.toml`: package metadata, dependencies, pytest config, console script.
- `README.md`: local setup and first-run commands.
- `src/pig_tracker/config.py`: environment-driven settings and storage paths.
- `src/pig_tracker/domain.py`: shared enums and dataclasses for detections, tracks, tracklets, and identities.
- `src/pig_tracker/db.py`: SQLModel engine/session helpers and schema creation.
- `src/pig_tracker/models.py`: database tables for videos, jobs, tracklets, pigs, labels, model versions, and exports.
- `src/pig_tracker/storage.py`: local file layout for uploads, crops, clips, models, and exports.
- `src/pig_tracker/detector.py`: YOLOv8 detector interface and Ultralytics implementation.
- `src/pig_tracker/tracker.py`: MOT tracker interface and BoT-SORT adapter.
- `src/pig_tracker/tracklets.py`: tracklet generation, quality flags, and representative crop selection.
- `src/pig_tracker/identity.py`: pig identity creation, ReID embedding interface, similarity matching, and model version registration.
- `src/pig_tracker/pipeline.py`: end-to-end video processing orchestration.
- `src/pig_tracker/exports.py`: annotated MP4 and CSV/JSON export generation.
- `src/pig_tracker/api.py`: FastAPI app, upload, status, review, training, and export endpoints.
- `src/pig_tracker/templates/*.html`: minimal server-rendered review UI.
- `tests/`: focused unit and API tests.

## Task 1: Project Scaffold And Settings

**Files:**
- Create: `pyproject.toml`
- Create: `README.md`
- Create: `src/pig_tracker/__init__.py`
- Create: `src/pig_tracker/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing settings test**

```python
# tests/test_config.py
from pathlib import Path

from pig_tracker.config import Settings


def test_settings_create_storage_directories(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url="sqlite:///test.db")

    settings.ensure_directories()

    assert settings.upload_dir == tmp_path / "data" / "uploads"
    assert settings.upload_dir.exists()
    assert settings.crop_dir.exists()
    assert settings.clip_dir.exists()
    assert settings.export_dir.exists()
    assert settings.model_dir.exists()
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `pytest tests/test_config.py -q`

Expected: FAIL because `pig_tracker.config` does not exist.

- [ ] **Step 3: Create package metadata**

```toml
# pyproject.toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "pig-tracker"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
  "pydantic-settings>=2.2",
]

[project.optional-dependencies]
api = [
  "fastapi>=0.110",
  "jinja2>=3.1",
  "python-multipart>=0.0.9",
  "sqlmodel>=0.0.16",
  "uvicorn[standard]>=0.29",
]
dev = [
  "httpx>=0.27",
  "pytest>=8.1",
  "pytest-cov>=5.0",
]
vision = [
  "numpy>=1.26,<2.3",
  "opencv-python>=4.9",
  "pandas>=2.2",
  "ultralytics>=8.2",
]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]
```

- [ ] **Step 4: Implement settings**

```python
# src/pig_tracker/__init__.py
__version__ = "0.1.0"
```

```python
# src/pig_tracker/config.py
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PIG_TRACKER_", extra="ignore")

    data_dir: Path = Path("data")
    database_url: str = "sqlite:///data/pig_tracker.db"
    yolo_model: str = "yolov8n.pt"
    detection_confidence: float = Field(default=0.35, ge=0.0, le=1.0)
    reid_match_threshold: float = Field(default=0.78, ge=0.0, le=1.0)
    reid_ambiguity_margin: float = Field(default=0.05, ge=0.0, le=1.0)

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def crop_dir(self) -> Path:
        return self.data_dir / "crops"

    @property
    def clip_dir(self) -> Path:
        return self.data_dir / "clips"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def model_dir(self) -> Path:
        return self.data_dir / "models"

    def ensure_directories(self) -> None:
        for path in [self.upload_dir, self.crop_dir, self.clip_dir, self.export_dir, self.model_dir]:
            path.mkdir(parents=True, exist_ok=True)
```

````markdown
# README.md
# Pig Tracker

Offline-first pig tracking system using YOLOv8, BoT-SORT style tracking, reviewable tracklets, and a Pig ReID training loop. AVI input videos are supported.

## Local setup

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev]"
python -m pytest -q
```

The API server command will be available after the FastAPI task is implemented. For the full system later, install API and vision dependencies with:

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,vision]"
```
````

- [ ] **Step 5: Run the test to verify it passes**

Run: `pytest tests/test_config.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml README.md src/pig_tracker/__init__.py src/pig_tracker/config.py tests/test_config.py
git commit -m "chore: scaffold pig tracker project"
```

## Task 2: Database Models And Local Storage

**Files:**
- Create: `src/pig_tracker/domain.py`
- Create: `src/pig_tracker/models.py`
- Create: `src/pig_tracker/db.py`
- Create: `src/pig_tracker/storage.py`
- Test: `tests/test_storage_and_models.py`

- [ ] **Step 1: Write failing tests for schema and storage paths**

```python
# tests/test_storage_and_models.py
from pathlib import Path

from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.models import Pig, Tracklet, Video, VideoStatus
from pig_tracker.storage import LocalStorage


def test_create_video_and_tracklet_records(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)

    with Session(engine) as session:
        video = Video(filename="pen-a.mp4", original_path="/tmp/pen-a.mp4")
        session.add(video)
        session.commit()
        session.refresh(video)

        tracklet = Tracklet(video_id=video.id, short_track_id=7, start_frame=10, end_frame=42)
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)

        saved = session.exec(select(Video)).one()
        assert saved.status == VideoStatus.UPLOADED
        assert tracklet.video_id == saved.id


def test_local_storage_allocates_paths(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    storage = LocalStorage(settings)

    upload_path = storage.video_upload_path("abc123", "barn.mp4")
    crop_path = storage.tracklet_crop_path("tracklet-1", 3)

    assert upload_path == tmp_path / "data" / "uploads" / "abc123" / "barn.mp4"
    assert crop_path == tmp_path / "data" / "crops" / "tracklet-1" / "000003.jpg"
    assert crop_path.parent.exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_storage_and_models.py -q`

Expected: FAIL because database and storage modules do not exist.

- [ ] **Step 3: Implement domain values and models**

```python
# src/pig_tracker/domain.py
from dataclasses import dataclass
from enum import StrEnum


class TrackletQuality(StrEnum):
    GOOD = "good"
    LOW_CONFIDENCE = "low_confidence"
    OCCLUDED = "occluded"
    MIXED = "mixed"


class ReviewStatus(StrEnum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"


@dataclass(frozen=True)
class Detection:
    frame_index: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int


@dataclass(frozen=True)
class TrackPoint:
    frame_index: int
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
```

```python
# src/pig_tracker/models.py
from datetime import datetime, timezone
from enum import StrEnum

from sqlmodel import Field, SQLModel

from pig_tracker.domain import ReviewStatus, TrackletQuality


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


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
    status: VideoStatus = Field(default=VideoStatus.UPLOADED)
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
    quality: TrackletQuality = Field(default=TrackletQuality.GOOD)
    review_status: ReviewStatus = Field(default=ReviewStatus.PENDING)
    assigned_pig_id: int | None = Field(default=None, foreign_key="pig.id")
    representative_crop_path: str | None = None
    trajectory_json_path: str | None = None
    created_at: datetime = Field(default_factory=utc_now)


class ProcessingJob(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    video_id: int = Field(index=True, foreign_key="video.id")
    status: JobStatus = Field(default=JobStatus.QUEUED)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class ReIDModelVersion(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    version: str = Field(index=True, unique=True)
    artifact_path: str
    training_sample_count: int
    created_at: datetime = Field(default_factory=utc_now)
```

```python
# src/pig_tracker/db.py
from collections.abc import Generator

from sqlmodel import Session, SQLModel, create_engine
from sqlalchemy.engine import Engine

from pig_tracker.config import Settings


def make_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, connect_args=connect_args)


def create_db_and_tables(engine: Engine) -> None:
    SQLModel.metadata.create_all(engine)


def get_session(engine: Engine) -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session


def engine_from_settings(settings: Settings) -> Engine:
    return make_engine(settings.database_url)
```

```python
# src/pig_tracker/storage.py
from pathlib import Path
from uuid import uuid4

from pig_tracker.config import Settings


class LocalStorage:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.settings.ensure_directories()

    def new_video_id(self) -> str:
        return uuid4().hex

    def video_upload_path(self, video_key: str, filename: str) -> Path:
        directory = self.settings.upload_dir / video_key
        directory.mkdir(parents=True, exist_ok=True)
        return directory / filename

    def tracklet_crop_path(self, tracklet_key: str, frame_number: int) -> Path:
        directory = self.settings.crop_dir / tracklet_key
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{frame_number:06d}.jpg"

    def model_artifact_path(self, version: str) -> Path:
        self.settings.model_dir.mkdir(parents=True, exist_ok=True)
        return self.settings.model_dir / f"{version}.json"

    def export_path(self, video_id: int, suffix: str) -> Path:
        directory = self.settings.export_dir / str(video_id)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / suffix
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_storage_and_models.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/domain.py src/pig_tracker/models.py src/pig_tracker/db.py src/pig_tracker/storage.py tests/test_storage_and_models.py
git commit -m "feat: add persistence and local storage"
```

## Task 3: Detector And Tracker Interfaces

**Files:**
- Create: `src/pig_tracker/detector.py`
- Create: `src/pig_tracker/tracker.py`
- Test: `tests/test_detector_tracker.py`

- [ ] **Step 1: Write failing interface tests using fakes**

```python
# tests/test_detector_tracker.py
import numpy as np

from pig_tracker.detector import FakeDetector
from pig_tracker.tracker import SimpleIoUTracker


def test_fake_detector_returns_configured_detections() -> None:
    detector = FakeDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    detections = detector.detect(frame, frame_index=5)

    assert len(detections) == 1
    assert detections[0].frame_index == 5
    assert detections[0].confidence == 0.9


def test_simple_tracker_keeps_id_for_overlapping_box() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.2)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    first = tracker.update(frame, FakeDetector().detect(frame, frame_index=0))
    second = tracker.update(frame, FakeDetector().detect(frame, frame_index=1))

    assert first[0].track_id == second[0].track_id
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_detector_tracker.py -q`

Expected: FAIL because modules do not exist.

- [ ] **Step 3: Implement detector interface and YOLOv8 adapter**

```python
# src/pig_tracker/detector.py
from typing import Protocol

import numpy as np

from pig_tracker.domain import Detection


class Detector(Protocol):
    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        ...


class FakeDetector:
    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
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


class YOLOv8Detector:
    def __init__(self, model_path: str, confidence: float = 0.35, pig_class_id: int = 0) -> None:
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence = confidence
        self.pig_class_id = pig_class_id

    def detect(self, frame: np.ndarray, frame_index: int) -> list[Detection]:
        results = self.model.predict(frame, conf=self.confidence, verbose=False)
        detections: list[Detection] = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls.item())
                if class_id != self.pig_class_id:
                    continue
                confidence = float(box.conf.item())
                x1, y1, x2, y2 = [float(value) for value in box.xyxy[0].tolist()]
                detections.append(Detection(frame_index, x1, y1, x2, y2, confidence, class_id))
        return detections
```

- [ ] **Step 4: Implement tracker interface with testable IoU tracker**

```python
# src/pig_tracker/tracker.py
from typing import Protocol

import numpy as np

from pig_tracker.domain import Detection, TrackPoint


class Tracker(Protocol):
    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        ...


def iou(left: Detection | TrackPoint, right: Detection | TrackPoint) -> float:
    x1 = max(left.x1, right.x1)
    y1 = max(left.y1, right.y1)
    x2 = min(left.x2, right.x2)
    y2 = min(left.y2, right.y2)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    right_area = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    union = left_area + right_area - intersection
    return 0.0 if union == 0 else intersection / union


class SimpleIoUTracker:
    def __init__(self, iou_threshold: float = 0.3) -> None:
        self.iou_threshold = iou_threshold
        self.next_track_id = 1
        self.last_points: list[TrackPoint] = []

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        points: list[TrackPoint] = []
        used_track_ids: set[int] = set()
        for detection in detections:
            best = max(self.last_points, key=lambda point: iou(point, detection), default=None)
            if best is not None and iou(best, detection) >= self.iou_threshold and best.track_id not in used_track_ids:
                track_id = best.track_id
            else:
                track_id = self.next_track_id
                self.next_track_id += 1
            used_track_ids.add(track_id)
            points.append(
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
        self.last_points = points
        return points


class BoTSORTTracker:
    def __init__(self) -> None:
        self.fallback = SimpleIoUTracker()

    def update(self, frame: np.ndarray, detections: list[Detection]) -> list[TrackPoint]:
        # Ultralytics tracker integration is wired in the pipeline task. This adapter preserves the boundary.
        return self.fallback.update(frame, detections)
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_detector_tracker.py -q`

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/pig_tracker/detector.py src/pig_tracker/tracker.py tests/test_detector_tracker.py
git commit -m "feat: add detector and tracker interfaces"
```

## Task 4: Tracklet Generation

**Files:**
- Create: `src/pig_tracker/tracklets.py`
- Test: `tests/test_tracklets.py`

- [ ] **Step 1: Write failing tracklet generation test**

```python
# tests/test_tracklets.py
from pig_tracker.domain import TrackPoint, TrackletQuality
from pig_tracker.tracklets import group_tracklets, score_tracklet_quality


def point(frame: int, track_id: int, confidence: float = 0.9) -> TrackPoint:
    return TrackPoint(frame, track_id, 10, 10, 40, 40, confidence)


def test_group_tracklets_by_short_track_id() -> None:
    grouped = group_tracklets([point(0, 2), point(1, 2), point(3, 8)])

    assert len(grouped) == 2
    assert grouped[0].short_track_id == 2
    assert grouped[0].start_frame == 0
    assert grouped[0].end_frame == 1


def test_low_confidence_tracklet_is_flagged() -> None:
    quality = score_tracklet_quality([point(0, 1, confidence=0.2), point(1, 1, confidence=0.3)])

    assert quality == TrackletQuality.LOW_CONFIDENCE
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tracklets.py -q`

Expected: FAIL because `tracklets.py` does not exist.

- [ ] **Step 3: Implement grouping and quality scoring**

```python
# src/pig_tracker/tracklets.py
from dataclasses import dataclass
from statistics import mean

from pig_tracker.domain import TrackPoint, TrackletQuality


@dataclass(frozen=True)
class TrackletCandidate:
    short_track_id: int
    start_frame: int
    end_frame: int
    points: list[TrackPoint]
    quality: TrackletQuality


def score_tracklet_quality(points: list[TrackPoint], min_mean_confidence: float = 0.5) -> TrackletQuality:
    if not points:
        return TrackletQuality.LOW_CONFIDENCE
    if mean(point.confidence for point in points) < min_mean_confidence:
        return TrackletQuality.LOW_CONFIDENCE
    return TrackletQuality.GOOD


def group_tracklets(points: list[TrackPoint]) -> list[TrackletCandidate]:
    by_track_id: dict[int, list[TrackPoint]] = {}
    for point in points:
        by_track_id.setdefault(point.track_id, []).append(point)

    candidates: list[TrackletCandidate] = []
    for track_id, track_points in sorted(by_track_id.items()):
        ordered = sorted(track_points, key=lambda item: item.frame_index)
        candidates.append(
            TrackletCandidate(
                short_track_id=track_id,
                start_frame=ordered[0].frame_index,
                end_frame=ordered[-1].frame_index,
                points=ordered,
                quality=score_tracklet_quality(ordered),
            )
        )
    return candidates
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_tracklets.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/tracklets.py tests/test_tracklets.py
git commit -m "feat: generate reviewable tracklets"
```

## Task 5: Video Processing Pipeline

**Files:**
- Create: `src/pig_tracker/pipeline.py`
- Test: `tests/test_pipeline.py`

- [ ] **Step 1: Write failing pipeline test with fakes**

```python
# tests/test_pipeline.py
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
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64))
    for _ in range(3):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()


def test_process_video_creates_tracklet_records(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    settings = Settings(data_dir=tmp_path / "data")
    storage = LocalStorage(settings)
    video_path = tmp_path / "input.mp4"
    make_video(video_path)

    with Session(engine) as session:
        video = Video(filename="input.mp4", original_path=str(video_path))
        session.add(video)
        session.commit()
        session.refresh(video)

        processor = VideoProcessor(FakeDetector(), SimpleIoUTracker(), storage)
        processor.process(session, video.id)

        saved_video = session.get(Video, video.id)
        tracklets = session.exec(select(Tracklet)).all()

    assert saved_video.status == VideoStatus.PROCESSED
    assert len(tracklets) == 1
    assert tracklets[0].start_frame == 0
    assert tracklets[0].end_frame == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pipeline.py -q`

Expected: FAIL because `VideoProcessor` does not exist.

- [ ] **Step 3: Implement processor**

```python
# src/pig_tracker/pipeline.py
import json

import cv2
from sqlmodel import Session

from pig_tracker.detector import Detector
from pig_tracker.models import Tracklet, Video, VideoStatus
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import Tracker
from pig_tracker.tracklets import group_tracklets


class VideoProcessor:
    def __init__(self, detector: Detector, tracker: Tracker, storage: LocalStorage) -> None:
        self.detector = detector
        self.tracker = tracker
        self.storage = storage

    def process(self, session: Session, video_id: int) -> None:
        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"Video {video_id} does not exist")

        video.status = VideoStatus.PROCESSING
        session.add(video)
        session.commit()

        capture = cv2.VideoCapture(video.original_path)
        if not capture.isOpened():
            video.status = VideoStatus.FAILED
            session.add(video)
            session.commit()
            raise ValueError(f"Cannot open video file: {video.original_path}")

        all_points = []
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            detections = self.detector.detect(frame, frame_index)
            all_points.extend(self.tracker.update(frame, detections))
            frame_index += 1
        capture.release()

        video.frame_count = frame_index
        for candidate in group_tracklets(all_points):
            trajectory_path = self.storage.export_path(video.id or 0, f"tracklet-{candidate.short_track_id}.json")
            trajectory_path.write_text(
                json.dumps([point.__dict__ for point in candidate.points], indent=2),
                encoding="utf-8",
            )
            session.add(
                Tracklet(
                    video_id=video.id or video_id,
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
```

- [ ] **Step 4: Run test**

Run: `pytest tests/test_pipeline.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/pipeline.py tests/test_pipeline.py
git commit -m "feat: process videos into tracklets"
```

## Task 6: Identity Review And ReID Model Registry

**Files:**
- Create: `src/pig_tracker/identity.py`
- Test: `tests/test_identity.py`

- [ ] **Step 1: Write failing identity tests**

```python
# tests/test_identity.py
from pathlib import Path

from sqlmodel import Session

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.domain import ReviewStatus
from pig_tracker.identity import IdentityService
from pig_tracker.models import Pig, ReIDModelVersion, Tracklet, Video
from pig_tracker.storage import LocalStorage


def test_confirm_tracklet_creates_pig_when_needed(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))

    with Session(engine) as session:
        video = Video(filename="a.mp4", original_path="/tmp/a.mp4")
        session.add(video)
        session.commit()
        session.refresh(video)
        tracklet = Tracklet(video_id=video.id, short_track_id=1, start_frame=0, end_frame=5)
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)

        service = IdentityService(storage)
        service.confirm_tracklet(session, tracklet.id, "Pig_001")

        saved = session.get(Tracklet, tracklet.id)
        pig = session.get(Pig, saved.assigned_pig_id)

    assert saved.review_status == ReviewStatus.CONFIRMED
    assert pig.name == "Pig_001"


def test_register_reid_model_version(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))

    with Session(engine) as session:
        service = IdentityService(storage)
        version = service.register_reid_model(session, version="reid-001", sample_count=12)
        saved = session.get(ReIDModelVersion, version.id)

    assert saved.version == "reid-001"
    assert Path(saved.artifact_path).exists()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_identity.py -q`

Expected: FAIL because `identity.py` does not exist.

- [ ] **Step 3: Implement identity service**

```python
# src/pig_tracker/identity.py
import json
from dataclasses import dataclass

import numpy as np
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
    def __init__(self, storage: LocalStorage, match_threshold: float = 0.78, ambiguity_margin: float = 0.05) -> None:
        self.storage = storage
        self.match_threshold = match_threshold
        self.ambiguity_margin = ambiguity_margin

    def confirm_tracklet(self, session: Session, tracklet_id: int, pig_name: str) -> Tracklet:
        tracklet = session.get(Tracklet, tracklet_id)
        if tracklet is None:
            raise ValueError(f"Tracklet {tracklet_id} does not exist")
        pig = session.exec(select(Pig).where(Pig.name == pig_name)).first()
        if pig is None:
            pig = Pig(name=pig_name)
            session.add(pig)
            session.commit()
            session.refresh(pig)
        tracklet.assigned_pig_id = pig.id
        tracklet.review_status = ReviewStatus.CONFIRMED
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)
        return tracklet

    def reject_tracklet(self, session: Session, tracklet_id: int) -> Tracklet:
        tracklet = session.get(Tracklet, tracklet_id)
        if tracklet is None:
            raise ValueError(f"Tracklet {tracklet_id} does not exist")
        tracklet.review_status = ReviewStatus.REJECTED
        session.add(tracklet)
        session.commit()
        session.refresh(tracklet)
        return tracklet

    def register_reid_model(self, session: Session, version: str, sample_count: int) -> ReIDModelVersion:
        artifact_path = self.storage.model_artifact_path(version)
        artifact_path.write_text(json.dumps({"version": version, "sample_count": sample_count}), encoding="utf-8")
        model_version = ReIDModelVersion(
            version=version,
            artifact_path=str(artifact_path),
            training_sample_count=sample_count,
        )
        session.add(model_version)
        session.commit()
        session.refresh(model_version)
        return model_version

    def match_embedding(self, embedding: np.ndarray, feature_bank: dict[int, np.ndarray]) -> IdentityMatch | None:
        if not feature_bank:
            return None
        scores = []
        norm = np.linalg.norm(embedding)
        for pig_id, candidate in feature_bank.items():
            denominator = norm * np.linalg.norm(candidate)
            score = 0.0 if denominator == 0 else float(np.dot(embedding, candidate) / denominator)
            scores.append((pig_id, score))
        scores.sort(key=lambda item: item[1], reverse=True)
        best_pig_id, best_score = scores[0]
        if best_score < self.match_threshold:
            return None
        ambiguous = len(scores) > 1 and (best_score - scores[1][1]) < self.ambiguity_margin
        return IdentityMatch(best_pig_id, best_score, ambiguous)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_identity.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/identity.py tests/test_identity.py
git commit -m "feat: add identity review and reid registry"
```

## Task 7: CSV And Annotated Video Exports

**Files:**
- Create: `src/pig_tracker/exports.py`
- Test: `tests/test_exports.py`

- [ ] **Step 1: Write failing export tests**

```python
# tests/test_exports.py
import json
from pathlib import Path

import cv2
import numpy as np
from sqlmodel import Session

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.exports import ExportService
from pig_tracker.models import JobStatus, ProcessingJob, Tracklet, Video
from pig_tracker.storage import LocalStorage


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64))
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()


def test_export_tracklets_csv(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))
    trajectory = tmp_path / "trajectory.json"
    trajectory.write_text(json.dumps([{"frame_index": 0, "track_id": 1, "x1": 1, "y1": 2, "x2": 3, "y2": 4}]))

    with Session(engine) as session:
        video = Video(filename="a.mp4", original_path="/tmp/a.mp4")
        session.add(video)
        session.commit()
        session.refresh(video)
        session.add(Tracklet(video_id=video.id, short_track_id=1, start_frame=0, end_frame=0, trajectory_json_path=str(trajectory)))
        session.commit()

        output = ExportService(storage).export_tracklets_csv(session, video.id)

    text = output.read_text(encoding="utf-8")
    assert "video_id,tracklet_id,short_track_id,frame_index,x1,y1,x2,y2" in text
    assert ",1,1,0,1,2,3,4" in text


def test_export_annotated_video(tmp_path: Path) -> None:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    create_db_and_tables(engine)
    storage = LocalStorage(Settings(data_dir=tmp_path / "data"))
    video_path = tmp_path / "source.mp4"
    make_video(video_path)
    trajectory = tmp_path / "trajectory.json"
    trajectory.write_text(json.dumps([{"frame_index": 0, "track_id": 1, "x1": 1, "y1": 2, "x2": 30, "y2": 40}]))

    with Session(engine) as session:
        video = Video(filename="source.mp4", original_path=str(video_path))
        session.add(video)
        session.commit()
        session.refresh(video)
        session.add(Tracklet(video_id=video.id, short_track_id=1, start_frame=0, end_frame=0, trajectory_json_path=str(trajectory)))
        session.commit()

        output = ExportService(storage).export_annotated_video(session, video.id)

    assert output.exists()
    assert output.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_exports.py -q`

Expected: FAIL because `exports.py` does not exist.

- [ ] **Step 3: Implement CSV and annotated MP4 export**

```python
# src/pig_tracker/exports.py
import csv
import json
from pathlib import Path

import cv2
from sqlmodel import Session, select

from pig_tracker.models import Tracklet, Video
from pig_tracker.storage import LocalStorage


class ExportService:
    def __init__(self, storage: LocalStorage) -> None:
        self.storage = storage

    def export_tracklets_csv(self, session: Session, video_id: int) -> Path:
        output_path = self.storage.export_path(video_id, "tracklets.csv")
        tracklets = session.exec(select(Tracklet).where(Tracklet.video_id == video_id)).all()
        with output_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["video_id", "tracklet_id", "short_track_id", "frame_index", "x1", "y1", "x2", "y2"])
            for tracklet in tracklets:
                if not tracklet.trajectory_json_path:
                    continue
                points = json.loads(Path(tracklet.trajectory_json_path).read_text(encoding="utf-8"))
                for point in points:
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
        return output_path

    def export_annotated_video(self, session: Session, video_id: int) -> Path:
        video = session.get(Video, video_id)
        if video is None:
            raise ValueError(f"Video {video_id} does not exist")
        capture = cv2.VideoCapture(video.original_path)
        if not capture.isOpened():
            raise ValueError(f"Cannot open video file: {video.original_path}")

        fps = capture.get(cv2.CAP_PROP_FPS) or 5.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        output_path = self.storage.export_path(video_id, "annotated.mp4")
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

        boxes_by_frame: dict[int, list[tuple[int, dict]]] = {}
        tracklets = session.exec(select(Tracklet).where(Tracklet.video_id == video_id)).all()
        for tracklet in tracklets:
            if not tracklet.trajectory_json_path:
                continue
            points = json.loads(Path(tracklet.trajectory_json_path).read_text(encoding="utf-8"))
            for point in points:
                boxes_by_frame.setdefault(point["frame_index"], []).append((tracklet.short_track_id, point))

        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for short_track_id, point in boxes_by_frame.get(frame_index, []):
                x1, y1, x2, y2 = int(point["x1"]), int(point["y1"]), int(point["x2"]), int(point["y2"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 2)
                cv2.putText(frame, f"Track {short_track_id}", (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 180, 0), 1)
            writer.write(frame)
            frame_index += 1

        capture.release()
        writer.release()
        return output_path
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_exports.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/exports.py tests/test_exports.py
git commit -m "feat: export tracking results"
```

## Task 8: FastAPI Backend And Review Endpoints

**Files:**
- Create: `src/pig_tracker/api.py`
- Test: `tests/test_api.py`

- [ ] **Step 1: Write failing API tests**

```python
# tests/test_api.py
from pathlib import Path

from fastapi.testclient import TestClient

from pig_tracker.api import create_app
from pig_tracker.config import Settings


def test_upload_video_creates_record(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'api.db'}")
    app = create_app(settings)
    client = TestClient(app)

    response = client.post(
        "/videos",
        files={"file": ("sample.mp4", b"not-a-real-video", "video/mp4")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "sample.mp4"
    assert body["status"] == "uploaded"


def test_confirm_tracklet_endpoint(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'api.db'}")
    app = create_app(settings)
    client = TestClient(app)

    upload = client.post("/videos", files={"file": ("sample.mp4", b"video", "video/mp4")}).json()
    app.state.create_test_tracklet(video_id=upload["id"], short_track_id=1)

    response = client.post("/tracklets/1/confirm", json={"pig_name": "Pig_001"})

    assert response.status_code == 200
    assert response.json()["review_status"] == "confirmed"


def test_start_processing_job_endpoint(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'api.db'}")
    app = create_app(settings)
    client = TestClient(app)

    upload = client.post("/videos", files={"file": ("sample.mp4", b"video", "video/mp4")}).json()
    response = client.post(f"/videos/{upload['id']}/process")

    assert response.status_code == 202
    assert response.json()["status"] == "queued"

    job = client.get(f"/jobs/{response.json()['id']}")
    assert job.status_code == 200
    assert job.json()["video_id"] == upload["id"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_api.py -q`

Expected: FAIL because `api.py` does not exist.

- [ ] **Step 3: Implement API app**

```python
# src/pig_tracker/api.py
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from sqlmodel import Session, select

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.identity import IdentityService
from pig_tracker.models import JobStatus, ProcessingJob, Tracklet, Video
from pig_tracker.storage import LocalStorage


class ConfirmTrackletRequest(BaseModel):
    pig_name: str


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    storage = LocalStorage(settings)
    engine = make_engine(settings.database_url)
    create_db_and_tables(engine)
    identity = IdentityService(storage, settings.reid_match_threshold, settings.reid_ambiguity_margin)

    app = FastAPI(title="Pig Tracker")
    app.state.settings = settings
    app.state.storage = storage
    app.state.engine = engine

    def create_test_tracklet(video_id: int, short_track_id: int) -> Tracklet:
        with Session(engine) as session:
            tracklet = Tracklet(video_id=video_id, short_track_id=short_track_id, start_frame=0, end_frame=1)
            session.add(tracklet)
            session.commit()
            session.refresh(tracklet)
            return tracklet

    app.state.create_test_tracklet = create_test_tracklet

    @app.post("/videos", status_code=201)
    async def upload_video(file: UploadFile = File(...)) -> dict:
        video_key = storage.new_video_id()
        upload_path = storage.video_upload_path(video_key, file.filename or "video.mp4")
        content = await file.read()
        Path(upload_path).write_bytes(content)
        with Session(engine) as session:
            video = Video(filename=file.filename or "video.mp4", original_path=str(upload_path))
            session.add(video)
            session.commit()
            session.refresh(video)
            return {"id": video.id, "filename": video.filename, "status": video.status}

    @app.get("/tracklets")
    def list_tracklets() -> list[dict]:
        with Session(engine) as session:
            tracklets = session.exec(select(Tracklet)).all()
            return [tracklet.model_dump() for tracklet in tracklets]

    @app.post("/videos/{video_id}/process", status_code=202)
    def start_processing(video_id: int) -> dict:
        with Session(engine) as session:
            video = session.get(Video, video_id)
            if video is None:
                raise HTTPException(status_code=404, detail=f"Video {video_id} does not exist")
            job = ProcessingJob(video_id=video_id, status=JobStatus.QUEUED)
            session.add(job)
            session.commit()
            session.refresh(job)
            return job.model_dump()

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int) -> dict:
        with Session(engine) as session:
            job = session.get(ProcessingJob, job_id)
            if job is None:
                raise HTTPException(status_code=404, detail=f"Job {job_id} does not exist")
            return job.model_dump()

    @app.post("/tracklets/{tracklet_id}/confirm")
    def confirm_tracklet(tracklet_id: int, request: ConfirmTrackletRequest) -> dict:
        with Session(engine) as session:
            try:
                tracklet = identity.confirm_tracklet(session, tracklet_id, request.pig_name)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return tracklet.model_dump()

    return app
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_api.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/api.py tests/test_api.py
git commit -m "feat: add upload and review api"
```

## Task 9: Minimal Review UI

**Files:**
- Create: `src/pig_tracker/templates/tracklets.html`
- Modify: `src/pig_tracker/api.py`
- Test: `tests/test_review_ui.py`

- [ ] **Step 1: Write failing UI test**

```python
# tests/test_review_ui.py
from pathlib import Path

from fastapi.testclient import TestClient

from pig_tracker.api import create_app
from pig_tracker.config import Settings


def test_tracklet_review_page_renders(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'ui.db'}")
    app = create_app(settings)
    client = TestClient(app)
    upload = client.post("/videos", files={"file": ("sample.mp4", b"video", "video/mp4")}).json()
    app.state.create_test_tracklet(video_id=upload["id"], short_track_id=1)

    response = client.get("/review/tracklets")

    assert response.status_code == 200
    assert "Tracklet Review" in response.text
    assert "Pig name" in response.text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_review_ui.py -q`

Expected: FAIL because `/review/tracklets` is not implemented.

- [ ] **Step 3: Add template and route**

```html
<!-- src/pig_tracker/templates/tracklets.html -->
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Tracklet Review</title>
  </head>
  <body>
    <h1>Tracklet Review</h1>
    {% for tracklet in tracklets %}
      <section>
        <h2>Tracklet {{ tracklet.id }}</h2>
        <p>Short track ID: {{ tracklet.short_track_id }}</p>
        <p>Status: {{ tracklet.review_status }}</p>
        <form method="post" action="/tracklets/{{ tracklet.id }}/confirm-form">
          <label>Pig name <input name="pig_name" value="Pig_001"></label>
          <button type="submit">Confirm</button>
        </form>
      </section>
    {% endfor %}
  </body>
</html>
```

Modify `src/pig_tracker/api.py` imports:

```python
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.templating import Jinja2Templates
```

Add inside `create_app` after `app.state.engine = engine`:

```python
    templates = Jinja2Templates(directory="src/pig_tracker/templates")
```

Add routes before `return app`:

```python
    @app.get("/review/tracklets")
    def review_tracklets(request: Request):
        with Session(engine) as session:
            tracklets = session.exec(select(Tracklet)).all()
            return templates.TemplateResponse(
                request,
                "tracklets.html",
                {"tracklets": tracklets},
            )

    @app.post("/tracklets/{tracklet_id}/confirm-form")
    def confirm_tracklet_form(tracklet_id: int, pig_name: str = Form(...)):
        with Session(engine) as session:
            identity.confirm_tracklet(session, tracklet_id, pig_name)
        return RedirectResponse("/review/tracklets", status_code=303)
```

- [ ] **Step 4: Run UI test**

Run: `pytest tests/test_review_ui.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/pig_tracker/api.py src/pig_tracker/templates/tracklets.html tests/test_review_ui.py
git commit -m "feat: add tracklet review ui"
```

## Task 10: CLI Processing Command

**Files:**
- Create: `src/pig_tracker/cli.py`
- Modify: `pyproject.toml`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write failing CLI smoke test**

```python
# tests/test_cli.py
from pig_tracker.cli import build_processor


def test_build_processor_uses_fake_components_for_tests(tmp_path) -> None:
    processor = build_processor(data_dir=tmp_path, use_fake=True)

    assert processor.detector.__class__.__name__ == "FakeDetector"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cli.py -q`

Expected: FAIL because `cli.py` does not exist.

- [ ] **Step 3: Implement CLI builder and command**

```python
# src/pig_tracker/cli.py
from pathlib import Path

import typer
from sqlmodel import Session

from pig_tracker.config import Settings
from pig_tracker.db import create_db_and_tables, make_engine
from pig_tracker.detector import FakeDetector, YOLOv8Detector
from pig_tracker.pipeline import VideoProcessor
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import BoTSORTTracker, SimpleIoUTracker

app = typer.Typer()


def build_processor(data_dir: Path, use_fake: bool = False) -> VideoProcessor:
    settings = Settings(data_dir=data_dir)
    storage = LocalStorage(settings)
    detector = FakeDetector() if use_fake else YOLOv8Detector(settings.yolo_model, settings.detection_confidence)
    tracker = SimpleIoUTracker() if use_fake else BoTSORTTracker()
    return VideoProcessor(detector, tracker, storage)


@app.command()
def process(video_id: int, data_dir: Path = Path("data"), fake: bool = False) -> None:
    settings = Settings(data_dir=data_dir)
    engine = make_engine(settings.database_url)
    create_db_and_tables(engine)
    processor = build_processor(data_dir=data_dir, use_fake=fake)
    with Session(engine) as session:
        processor.process(session, video_id)
```

Modify `pyproject.toml` dependencies:

```toml
  "typer>=0.12",
```

Add script:

```toml
[project.scripts]
pig-tracker = "pig_tracker.cli:app"
```

- [ ] **Step 4: Run CLI test**

Run: `pytest tests/test_cli.py -q`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/pig_tracker/cli.py tests/test_cli.py
git commit -m "feat: add processing cli"
```

## Task 11: Integration Verification And Docs

**Files:**
- Modify: `README.md`
- Create: `tests/test_integration_smoke.py`

- [ ] **Step 1: Write integration smoke test**

```python
# tests/test_integration_smoke.py
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from sqlmodel import Session

from pig_tracker.api import create_app
from pig_tracker.config import Settings
from pig_tracker.detector import FakeDetector
from pig_tracker.pipeline import VideoProcessor
from pig_tracker.storage import LocalStorage
from pig_tracker.tracker import SimpleIoUTracker


def make_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (64, 64))
    for _ in range(2):
        writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
    writer.release()


def test_upload_process_review_flow(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data", database_url=f"sqlite:///{tmp_path / 'integration.db'}")
    app = create_app(settings)
    client = TestClient(app)
    sample = tmp_path / "sample.mp4"
    make_video(sample)

    response = client.post("/videos", files={"file": ("sample.mp4", sample.read_bytes(), "video/mp4")})
    video_id = response.json()["id"]

    with Session(app.state.engine) as session:
        processor = VideoProcessor(FakeDetector(), SimpleIoUTracker(), LocalStorage(settings))
        processor.process(session, video_id)

    tracklets = client.get("/tracklets").json()
    assert len(tracklets) == 1

    confirm = client.post(f"/tracklets/{tracklets[0]['id']}/confirm", json={"pig_name": "Pig_001"})
    assert confirm.status_code == 200
    assert confirm.json()["review_status"] == "confirmed"
```

- [ ] **Step 2: Run full test suite**

Run: `pytest -q`

Expected: PASS.

- [ ] **Step 3: Update README with verified workflow**

````markdown
## Verified smoke workflow

```bash
python -m pip install -i https://pypi.tuna.tsinghua.edu.cn/simple -e ".[dev,api,vision]"
pytest -q
uvicorn pig_tracker.api:create_app --factory --reload
```

Open:

- API docs: `http://127.0.0.1:8000/docs`
- Review UI: `http://127.0.0.1:8000/review/tracklets`

First phase limitations:

- BoT-SORT is represented by an adapter boundary and a deterministic IoU fallback until real video validation is performed.
- ReID training is versioned and registered, but model quality depends on reviewed pig identity samples.
- Offline video processing is supported before real-time camera ingestion.
````

- [ ] **Step 4: Commit**

```bash
git add README.md tests/test_integration_smoke.py
git commit -m "test: add end-to-end smoke coverage"
```

## Self-Review

Spec coverage:

- Video upload: Task 8 and Task 11.
- Asynchronous processing status: Task 2 and Task 8 create processing job records and job status endpoints.
- YOLOv8 detection: Task 3 and Task 10.
- BoT-SORT tracking boundary: Task 3 and Task 10.
- Tracklet creation: Task 4 and Task 5.
- Human identity binding: Task 6, Task 8, and Task 9.
- Versioned ReID training hook: Task 6.
- Long-term identity interface: Task 6.
- Exports: Task 7.
- Local persistence and storage: Task 2.
- Tests and smoke verification: every task includes tests; Task 11 verifies the core flow.

Known first-plan limits:

- This plan creates the production boundaries and a testable local MVP. It does not yet train a high-accuracy Pig ReID backbone.
- The BoT-SORT adapter is intentionally isolated; real Ultralytics BoT-SORT integration should be swapped behind the same `Tracker` boundary after basic tests pass with sample videos.
