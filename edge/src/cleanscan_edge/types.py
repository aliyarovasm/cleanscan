"""Core data types shared across the edge pipeline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Box = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class Detection:
    """One object found in a frame. Box is (x1, y1, x2, y2) in pixels."""

    label: str
    confidence: float
    box: Box
    track_id: int | None = None


@dataclass(frozen=True, slots=True)
class Frame:
    """A sampled video frame with its position in the source stream."""

    index: int
    timestamp_s: float
    image: np.ndarray  # BGR, as returned by OpenCV


@dataclass(frozen=True, slots=True)
class Event:
    """Something the rules engine noticed. `severity` is "info" or "violation"."""

    type: str
    severity: str
    timestamp_s: float
    message: str
    track_id: int | None = None
    zone: str | None = None
    box: Box | None = None
