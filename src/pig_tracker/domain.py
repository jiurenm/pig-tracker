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
