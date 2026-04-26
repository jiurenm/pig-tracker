from dataclasses import dataclass

from pig_tracker.domain import TrackPoint, TrackletQuality


@dataclass(frozen=True)
class TrackletCandidate:
    short_track_id: int
    start_frame: int
    end_frame: int
    points: tuple[TrackPoint, ...]
    quality: TrackletQuality


def score_tracklet_quality(
    points: list[TrackPoint] | tuple[TrackPoint, ...],
    min_mean_confidence: float = 0.5,
) -> TrackletQuality:
    if not points:
        return TrackletQuality.LOW_CONFIDENCE

    mean_confidence = sum(point.confidence for point in points) / len(points)
    if mean_confidence < min_mean_confidence:
        return TrackletQuality.LOW_CONFIDENCE

    return TrackletQuality.GOOD


def group_tracklets(points: list[TrackPoint] | tuple[TrackPoint, ...]) -> list[TrackletCandidate]:
    grouped_points: dict[int, list[TrackPoint]] = {}
    for point in points:
        grouped_points.setdefault(point.track_id, []).append(point)

    tracklets: list[TrackletCandidate] = []
    for track_id in sorted(grouped_points):
        sorted_points = tuple(sorted(grouped_points[track_id], key=lambda point: point.frame_index))
        tracklets.append(
            TrackletCandidate(
                short_track_id=track_id,
                start_frame=sorted_points[0].frame_index,
                end_frame=sorted_points[-1].frame_index,
                points=sorted_points,
                quality=score_tracklet_quality(sorted_points),
            )
        )

    return tracklets
