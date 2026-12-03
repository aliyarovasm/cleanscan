"""Draw zones, people and alert banners onto frames, with heads pixelated for privacy."""

from __future__ import annotations

from collections.abc import Callable

import cv2
import numpy as np

from cleanscan_edge.types import Box, Detection
from cleanscan_edge.zones import AUTO_ZONES, ZoneMap

GREEN = (80, 200, 80)
RED = (40, 40, 230)
AMBER = (0, 170, 255)
ZONE_COLORS = {"sink": (230, 160, 40), "prep": (60, 200, 220), "bin": (170, 90, 160), "board": (0, 150, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Keypoints from detectors/pose.py: (17 x 2 points, 17 scores), COCO order.
Pose = tuple[np.ndarray, np.ndarray]
FindPoses = Callable[[np.ndarray, list[Box]], list[Pose]]
HEAD_POINTS = range(5)  # nose, eyes, ears
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
SURE = 0.5  # both shoulders at least this confident, or the box alone decides
SEEN = 0.3  # a head point this confident counts when checking that the head is above the shoulders


def head_box(box: Box) -> Box:
    """Approximate head region of a standing person: the top ~22% of their box."""
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    return (x1 + 0.15 * w, y1, x2 - 0.15 * w, y1 + 0.22 * h)


def cut_off_at_bottom(box: Box, frame_height: int) -> bool:
    """True if the box reaches the bottom of the frame (detector boxes stop a few pixels short)."""
    return box[3] >= frame_height * 0.98 - 1


def blur_box(box: Box, frame_height: int, pose: Pose | None = None) -> Box:
    """Region to pixelate for privacy. Larger than `head_box` for close-ups.

    When the person is cut off by the bottom of the frame (a close camera), the head
    fills much more of the box, so the region spans the box width and grows with it.
    That also covers arms stretched out to a sink, so when `pose` shows both shoulders
    clearly, with the head above them, the region ends just below the shoulders. The
    pose only ever lowers how far down the region reaches; it never moves it.
    """
    x1, y1, x2, y2 = box
    if not cut_off_at_bottom(box, frame_height):
        return head_box(box)
    h, w = y2 - y1, x2 - x1
    bottom = y1 + min(h, max(0.22 * h, 0.8 * w))
    below_head = _below_head(pose, w) if pose is not None else None
    if below_head is not None:
        bottom = min(bottom, max(y1 + 0.22 * h, below_head))
    return (x1, y1, x2, bottom)


def _below_head(pose: Pose, box_width: float) -> float | None:
    """A line just below a close-up person's head, from their shoulders, or None if unsure."""
    points, scores = pose
    if min(scores[LEFT_SHOULDER], scores[RIGHT_SHOULDER]) < SURE:
        return None
    shoulders = max(points[LEFT_SHOULDER][1], points[RIGHT_SHOULDER][1])
    if any(scores[i] >= SEEN and points[i][1] > shoulders for i in HEAD_POINTS):
        return None  # head lower than the shoulders: leaning towards the camera
    # Seen from the side the shoulders overlap, so their distance is floored by the box width.
    width = max(float(np.hypot(*(points[LEFT_SHOULDER] - points[RIGHT_SHOULDER]))), 0.15 * box_width)
    return shoulders + 0.25 * width


def pixelate(image: np.ndarray, box: Box, block: int = 10) -> None:
    """Pixelate a region in place. Coarse enough to hide a face, fine enough to see a hat.

    Blocks are at least `block` pixels and at least 1/12 of the region width, so a
    close-up face is as unrecognisable as a small face on CCTV.
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    block = max(block, (x2 - x1) // 12)
    roi = image[y1:y2, x1:x2]
    small = cv2.resize(roi, (max(1, (x2 - x1) // block), max(1, (y2 - y1) // block)))
    image[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def _label(image: np.ndarray, text: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    y = max(th + 6, y)
    cv2.rectangle(image, (x, y - th - 6), (x + tw + 6, y), color, -1)
    cv2.putText(image, text, (x + 3, y - 4), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def draw_zones(
    image: np.ndarray,
    zone_map: ZoneMap,
    alert_zones: set[str] | None = None,
    zone_tags: dict[str, str] | None = None,
) -> None:
    """Zones with an active alert are drawn red; `zone_tags` adds live state to the label."""
    alert_zones = alert_zones or set()
    zone_tags = zone_tags or {}

    def color_of(zone) -> tuple[int, int, int]:
        return RED if zone.name in alert_zones else ZONE_COLORS.get(zone.kind, (200, 200, 200))

    overlay = image.copy()
    for zone in zone_map.zones:
        pts = zone_map.pixel_polygon(zone)
        color = color_of(zone)
        cv2.fillPoly(overlay, [pts], color)
        cv2.polylines(image, [pts], True, color, 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.18, image, 0.82, 0, dst=image)
    for zone in zone_map.zones:
        x, y = zone_map.pixel_polygon(zone).min(axis=0)
        text = f"{zone.kind}: {zone.name}" + (f" ({zone_tags[zone.name]})" if zone.name in zone_tags else "")
        _label(image, text, int(x) + 4, int(y) + 22, color_of(zone))
    # Sinks and bins found automatically in the whole picture: labelled bottom-left.
    auto = [(kind, name) for kind, name in AUTO_ZONES.items() if name in zone_tags]
    for i, (kind, name) in enumerate(auto):
        color = RED if name in alert_zones else ZONE_COLORS[kind]
        _label(image, f"{name}: {zone_tags[name]}", 10, image.shape[0] - 10 - 26 * i, color)


def render(
    image: np.ndarray,
    people: list[Detection],
    zone_map: ZoneMap | None = None,
    violators: set[int] | None = None,
    tags: dict[int, str] | None = None,
    banners: list[str] | None = None,
    blur_faces: bool = True,
    alert_zones: set[str] | None = None,
    zone_tags: dict[str, str] | None = None,
    extra_blur: list[Box] | None = None,
    find_poses: FindPoses | None = None,
) -> np.ndarray:
    """`extra_blur`: more person boxes to pixelate, e.g. detections not yet confirmed as tracks.
    `find_poses`: keypoints for close-up people, so their blur can stop at the shoulders."""
    out = image.copy()
    violators = violators or set()
    tags = tags or {}
    if blur_faces:
        boxes = [det.box for det in people] + (extra_blur or [])
        close = [i for i, box in enumerate(boxes) if cut_off_at_bottom(box, out.shape[0])]
        poses = {}
        if find_poses is not None and close:
            poses = dict(zip(close, find_poses(image, [boxes[i] for i in close]), strict=True))
        for i, box in enumerate(boxes):
            pixelate(out, blur_box(box, out.shape[0], poses.get(i)))
    if zone_map is not None:
        draw_zones(out, zone_map, alert_zones, zone_tags)
    for det in people:
        color = RED if det.track_id in violators else GREEN
        x1, y1, x2, y2 = (int(v) for v in det.box)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        text = f"#{det.track_id}" if det.track_id is not None else det.label
        if det.track_id in tags:
            text += f" {tags[det.track_id]}"
        _label(out, text, x1, y1, color)
    for i, line in enumerate(banners or []):
        _label(out, line, 10, 30 + i * 26, RED if line.startswith("ALERT") else AMBER)
    return out
