"""Zero-shot per-person checks: head covering and gloves.

Both use the shared image-text model (zero_shot.py) with no kitchen-specific
training: a crop of the head or hands is compared with "bad" and "good" text
prompts. Results are smoothed per person and only used when the camera config
enables `check_head_covering` / `check_gloves`. Measured in ml/EVAL.md: head
covering on hand-labelled demo-clip crops, gloves on photos of hands. Both sit
behind the same interface as a trained PPE detector, which can replace them.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np

from cleanscan_edge.annotate import blur_box, cut_off_at_bottom, head_box
from cleanscan_edge.detectors.zero_shot import DEFAULT_MODEL, PromptPair, ZeroShotModel
from cleanscan_edge.types import Detection

COVERED = [
    "a person wearing a hairnet",
    "a person wearing a chef hat",
    "a person wearing a baseball cap",
    "a person wearing a beanie hat",
    "a person wearing a head scarf",
]
BARE = [
    "a person with uncovered hair",
    "a person with a bald head",
    "a person with a hair bun",
    "a person with short hair and no hat",
]
GLOVED = [
    "hands wearing blue disposable gloves",
    "hands wearing black nitrile gloves",
    "hands wearing white latex gloves",
    "hands wearing clear plastic food gloves",
]
BARE_HANDS = [
    "bare hands holding food",
    "a cook touching food with bare hands",
    "bare fingers and fingernails",
    "a person with bare hands and no gloves",
]
# Seen from behind or with arms out of view: no answer rather than "bare".
HANDS_HIDDEN = [
    "the back of a person with their hands out of view",
    "a person seen from behind",
    "a torso with no hands visible",
    "a close-up of a person's face",
    "a person's neck, shoulders and shirt",
]

Crop = Callable[[np.ndarray, Detection], "np.ndarray | None"]


def head_crop(image: np.ndarray, det: Detection) -> np.ndarray | None:
    """Padded crop around a person's head, or None if it cannot be judged.

    People cut off by the frame edge are skipped (their head may be outside
    it), as are heads smaller than 32 px.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in head_box(det.box))
    bx1, by1, bx2, _ = det.box
    if by1 < 3 or bx1 < 3 or bx2 > width - 3 or (y2 - y1) < 32 or y2 > height:
        return None
    pad = int(0.25 * (y2 - y1))
    return image[max(0, y1 - pad) : y2 + pad, max(0, x1 - pad) : x2 + pad]


def hands_crop(image: np.ndarray, det: Detection) -> np.ndarray | None:
    """Crop where a working person's hands usually are, or None if too small.

    For a standing person that is 35-85% of their height. When the box is cut
    off by the bottom of the frame (a webcam that sees only the upper body),
    the hands can be anywhere below the head, so the crop runs from below the
    head (as estimated from the box for the privacy blur) to the bottom.
    """
    height, width = image.shape[:2]
    x1, y1, x2, y2 = det.box
    h = y2 - y1
    if cut_off_at_bottom(det.box, height):
        top, bottom = max(y1 + 0.35 * h, blur_box(det.box, height)[3]), y2
    else:
        top, bottom = y1 + 0.35 * h, y1 + 0.85 * h
    pad = 0.1 * (x2 - x1)
    cx1, cx2 = int(max(0, x1 - pad)), int(min(width, x2 + pad))
    cy1, cy2 = int(max(0, top)), int(min(height, bottom))
    if cy2 - cy1 < 48 or cx2 - cx1 < 32:
        return None
    return image[cy1:cy2, cx1:cx2]


class PersonCheck:
    """Asks one yes/no question about each tracked person and smooths the answer over time.

    `update()` returns {track_id: is_bad}, decided by majority over the last
    `window` checks. The model runs on every `every`-th frame only.
    """

    def __init__(self, question: PromptPair, crop: Crop, window: int = 5, every: int = 3) -> None:
        self.question = question
        self.crop = crop
        self.window = window
        self.every = every
        self._history: dict[int, deque[bool]] = {}
        self._calls = 0

    def reset(self) -> None:
        """Forget per-person history (call when switching to another camera)."""
        self._history.clear()
        self._calls = 0

    def update(self, image: np.ndarray, people: list[Detection]) -> dict[int, bool]:
        self._calls += 1
        if self._calls % self.every != 1 and self.every > 1:
            return self._smoothed(people)
        crops, ids = [], []
        for det in people:
            crop = self.crop(image, det)
            if det.track_id is not None and crop is not None:
                crops.append(crop)
                ids.append(det.track_id)
        for tid, p in zip(ids, self.question.p_bad(crops), strict=True):
            self._history.setdefault(tid, deque(maxlen=self.window)).append(p >= 0.5)
        return self._smoothed(people)

    def _smoothed(self, people: list[Detection]) -> dict[int, bool]:
        return {
            det.track_id: sum(h) > len(h) / 2
            for det in people
            if det.track_id is not None and (h := self._history.get(det.track_id))
        }


class HeadCoverClassifier(PersonCheck):
    """{track_id: True} means a bare head."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: str | None = None,
        window: int = 5,
        every: int = 3,
        model: ZeroShotModel | None = None,
    ) -> None:
        model = model or ZeroShotModel(model_id, device)
        super().__init__(PromptPair(model, bad=BARE, good=COVERED), head_crop, window, every)

    def p_covered(self, crops: list[np.ndarray]) -> list[float]:
        return [1.0 - p for p in self.question.p_bad(crops)]


class GloveClassifier(PersonCheck):
    """{track_id: True} means bare hands (no gloves)."""

    def __init__(self, model: ZeroShotModel, window: int = 5, every: int = 3) -> None:
        question = PromptPair(model, bad=BARE_HANDS, good=GLOVED, unclear=HANDS_HIDDEN)
        super().__init__(question, hands_crop, window, every)
