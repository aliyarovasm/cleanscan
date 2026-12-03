import numpy as np
import pytest

from cleanscan_edge.annotate import blur_box, render
from cleanscan_edge.detectors.pose import crop_person, decode
from cleanscan_edge.types import Detection

# A close-up at a sink in a 1280 x 720 frame: arms reach left, the head is above the frame.
REACHING = (355.0, 0.0, 1279.0, 717.0)
STANDING = (100.0, 50.0, 160.0, 500.0)


def pose(points: dict[int, tuple[float, float, float]]):
    """Keypoints given as {COCO index: (x, y, score)}; the others unseen."""
    xy, scores = np.zeros((17, 2), np.float32), np.zeros(17, np.float32)
    for i, (x, y, s) in points.items():
        xy[i], scores[i] = (x, y), s
    return xy, scores


SHOULDERS = pose({5: (1203, 46, 0.74), 6: (1082, 46, 0.76)})


def test_close_up_blur_stops_below_clear_shoulders() -> None:
    assert blur_box(REACHING, 720) == REACHING  # the box alone: the whole person, hands included
    x1, y1, x2, y2 = blur_box(REACHING, 720, SHOULDERS)
    assert (x1, y1, x2) == (355, 0, 1279)  # still the full width
    assert 157 < y2 < 200  # the head band only, so the hands below stay visible


def test_unsure_pose_leaves_the_close_up_blur_alone() -> None:
    unsure = pose({5: (1203, 46, 0.74), 6: (1082, 46, 0.3)})
    leaning = pose({0: (1100, 300, 0.6), 5: (1203, 46, 0.74), 6: (1082, 46, 0.76)})  # head below shoulders
    for p in (unsure, leaning):
        assert blur_box(REACHING, 720, p) == blur_box(REACHING, 720)
    assert blur_box(STANDING, 720, SHOULDERS) == blur_box(STANDING, 720)


def test_render_asks_for_poses_of_close_ups_only() -> None:
    asked = []

    def find_poses(image, boxes):
        asked.append(boxes)
        return [SHOULDERS for _ in boxes]

    image = np.full((720, 1280, 3), 200, np.uint8)
    image[600:, :] = np.random.default_rng(0).integers(0, 255, (120, 1280, 3), dtype=np.uint8)
    people = [Detection("person", 0.9, STANDING, 1), Detection("person", 0.9, REACHING, 2)]
    out = render(image, people, find_poses=find_poses)
    assert asked == [[REACHING]]
    assert np.array_equal(out[650:700, 400:1200], image[650:700, 400:1200])  # hands area left sharp


def test_pose_heatmap_peaks_map_back_to_the_picture() -> None:
    rgb = np.zeros((720, 1280, 3), np.uint8)
    rgb[298:303, 498:503] = 255  # a dot at the centre of the box
    crop, frame = crop_person(rgb, (400, 100, 600, 500))
    assert crop.shape == (256, 192, 3) and crop[128, 96].max() > 0
    heatmaps = np.zeros((17, 64, 48), np.float32)
    heatmaps[0, 32, 24] = 0.9  # the middle of the heatmap
    points, scores = decode(heatmaps, frame)
    assert tuple(points[0]) == pytest.approx((500, 300), abs=1) and scores[0] == pytest.approx(0.9)
