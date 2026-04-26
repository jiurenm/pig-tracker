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


def test_group_tracklets_sorts_groups_and_points_without_mutating_input() -> None:
    points = [point(4, 9), point(3, 2), point(1, 2), point(2, 9)]

    grouped = group_tracklets(points)

    assert [tracklet.short_track_id for tracklet in grouped] == [2, 9]
    assert [point.frame_index for point in grouped[0].points] == [1, 3]
    assert [point.frame_index for point in grouped[1].points] == [2, 4]
    assert [point.frame_index for point in points] == [4, 3, 1, 2]


def test_good_confidence_tracklet_is_good() -> None:
    quality = score_tracklet_quality([point(0, 1, confidence=0.5), point(1, 1, confidence=0.7)])

    assert quality == TrackletQuality.GOOD


def test_empty_tracklet_is_low_confidence() -> None:
    assert score_tracklet_quality([]) == TrackletQuality.LOW_CONFIDENCE
