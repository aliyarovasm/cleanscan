import pytest

from cleanscan_edge.tracking import IoUTracker, iou, remove_duplicates
from cleanscan_edge.types import Detection


def person(x: float, y: float = 0, w: float = 50, h: float = 100, conf: float = 0.9) -> Detection:
    return Detection(label="person", confidence=conf, box=(x, y, x + w, y + h))


def ids(dets: list[Detection]) -> list[int | None]:
    return [d.track_id for d in dets]


def test_iou() -> None:
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_remove_duplicates_keeps_most_confident() -> None:
    full = person(0, conf=0.9)
    inner = person(5, 10, 30, 50, conf=0.6)  # mostly inside `full`
    other = person(200)
    assert remove_duplicates([inner, full, other]) == [full, other]


def test_new_people_reported_after_min_hits() -> None:
    tracker = IoUTracker(min_hits=3)
    assert tracker.update([person(0)]) == []
    assert tracker.update([person(2)]) == []
    assert ids(tracker.update([person(4)])) == [1]


def test_ids_stay_stable_while_people_move() -> None:
    tracker = IoUTracker(min_hits=1)
    first = tracker.update([person(0), person(200)])
    second = tracker.update([person(205), person(5)])  # order swapped, small moves
    assert ids(first) == [1, 2]
    assert {d.track_id: d.box[0] for d in second} == {1: 5, 2: 205}


def test_low_confidence_continues_but_never_starts_a_track() -> None:
    tracker = IoUTracker(min_hits=1)
    tracker.update([person(0)])
    assert ids(tracker.update([person(3, conf=0.3)])) == [1]  # partly hidden, same person
    assert tracker.update([person(300, conf=0.3)]) == []  # unknown low-confidence box ignored


def test_lost_person_rejoins_with_same_id() -> None:
    tracker = IoUTracker(min_hits=1)
    tracker.update([person(0)])
    tracker.update([])  # hidden for two frames
    tracker.update([])
    assert ids(tracker.update([person(20)])) == [1]  # reappears nearby: IoU too low, but rejoined


def test_track_expires_after_max_missed() -> None:
    tracker = IoUTracker(min_hits=1, max_missed=1)
    tracker.update([person(0)])
    tracker.update([])
    tracker.update([])
    assert ids(tracker.update([person(0)])) == [2]
