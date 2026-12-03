"""Camera zones (sink, food prep, ...) drawn as polygons in normalised 0-1 coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cleanscan_edge.types import Box

ZONE_KINDS = {"sink", "prep", "bin", "board"}

# When a camera has no sink, bin or board zone, those checks look at the
# whole picture and report under these names (e.g. a handheld test camera).
AUTO_ZONES = {"sink": "sink in view", "bin": "bin in view", "board": "board in view"}

# The "hands band" of a standing person: where their hands are when they work.
HANDS_TOP, HANDS_BOTTOM = 0.35, 0.80


@dataclass(frozen=True, slots=True)
class Zone:
    name: str
    kind: str
    polygon: tuple[tuple[float, float], ...]

    def __post_init__(self) -> None:
        if self.kind not in ZONE_KINDS:
            raise ValueError(f"Unknown zone kind {self.kind!r}; expected one of {sorted(ZONE_KINDS)}")
        if len(self.polygon) < 3:
            raise ValueError(f"Zone {self.name!r} needs at least 3 points")


class ZoneMap:
    """Answers "how much of this person's hands band is inside zone X?" quickly."""

    def __init__(self, zones: list[Zone], width: int, height: int) -> None:
        self.zones = zones
        self.width, self.height = width, height
        self._integrals: dict[str, np.ndarray] = {}
        for zone in zones:
            mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(mask, [self.pixel_polygon(zone)], 1)
            self._integrals[zone.name] = cv2.integral(mask)

    def pixel_polygon(self, zone: Zone) -> np.ndarray:
        pts = np.array(zone.polygon, dtype=np.float32) * (self.width, self.height)
        return pts.round().astype(np.int32)

    def rect(self, zone: Zone) -> Box:
        """Bounding rectangle of the zone in pixels."""
        x, y, w, h = cv2.boundingRect(self.pixel_polygon(zone))
        return (max(0, x), max(0, y), min(self.width, x + w), min(self.height, y + h))

    def overlap(self, zone: Zone, box: Box) -> float:
        """Fraction of the box's hands band that lies inside the zone (0-1)."""
        x1, y1, x2, y2 = box
        h = y2 - y1
        top, bottom = y1 + HANDS_TOP * h, y1 + HANDS_BOTTOM * h
        cx1, cy1 = int(np.clip(x1, 0, self.width)), int(np.clip(top, 0, self.height))
        cx2, cy2 = int(np.clip(x2, 0, self.width)), int(np.clip(bottom, 0, self.height))
        area = (cx2 - cx1) * (cy2 - cy1)
        if area <= 0:
            return 0.0
        ii = self._integrals[zone.name]
        inside = ii[cy2, cx2] - ii[cy1, cx2] - ii[cy2, cx1] + ii[cy1, cx1]
        return float(inside) / area

    def kind_of(self, name: str) -> str:
        """Kind of a zone or of an automatic "... in view" name."""
        auto = {v: k for k, v in AUTO_ZONES.items()}
        return auto.get(name) or next(z.kind for z in self.zones if z.name == name)

    def zones_for(self, box: Box, min_overlap: float = 0.25) -> list[Zone]:
        return [z for z in self.zones if self.overlap(z, box) >= min_overlap]
