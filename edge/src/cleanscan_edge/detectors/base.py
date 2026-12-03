"""Detector interface. Every model (COCO person, PPE, bins) implements this."""

from __future__ import annotations

from typing import Protocol

import numpy as np

from cleanscan_edge.types import Detection


class Detector(Protocol):
    def predict(self, image: np.ndarray) -> list[Detection]:
        """Return detections for one BGR image."""
        ...
