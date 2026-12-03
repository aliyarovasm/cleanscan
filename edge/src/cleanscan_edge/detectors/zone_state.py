"""Zero-shot sink and bin checks: is the sink cleared, is the bin full?

Two modes, both using the shared image-text model:

- Zone mode (fixed CCTV): the sink or bin zone from the camera config is
  cropped and compared with "bad" and "good" prompts. A zone is skipped while
  people cover a large part of it (someone washing up or emptying the bin).
- Auto mode (no zone of that kind, e.g. a handheld test camera): the whole
  picture is compared with sink, bin and "something else" prompts. If it
  shows a sink or bin, its state is reported under "sink in view" /
  "bin in view".

Answers are smoothed over the last few checks. Measured in ml/EVAL.md on
photos of sinks and bins and on two handheld kitchen recordings.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch

from cleanscan_edge.detectors.zero_shot import ZeroShotModel
from cleanscan_edge.types import Box, Detection
from cleanscan_edge.zones import AUTO_ZONES, ZoneMap

# "bad" prompts first, then "good". Chosen on the first handheld test recording (ml/EVAL.md).
PROMPTS = {
    "sink": (
        [
            "a kitchen sink with dirty dishes in it",
            "a sink with a bowl of leftover food in it",
            "food scraps and dirty bowls left in a kitchen sink",
            "a cluttered kitchen sink",
        ],
        [
            "an empty clean kitchen sink",
            "an empty stainless steel sink with nothing in it",
            "a clean empty sink basin",
            "a clean dry kitchen sink",
        ],
    ),
    "bin": (
        [
            "an overflowing trash bin",
            "a trash can full of garbage",
            "garbage bins filled to the top with rubbish",
            "a full rubbish bin with trash piled up",
        ],
        [
            "an empty trash bin",
            "an empty trash can with a clean bin bag",
            "an empty rubbish bin",
            "a trash can with a closed lid",
        ],
    ),
}
# Auto mode: what the picture shows when it is neither a sink nor a bin.
OTHER = [
    "a selfie of a person's face",
    "a person looking at a laptop camera",
    "a kitchen wall and ceiling",
    "a kitchen counter",
    "a room ceiling with lights",
    "a hallway",
    "a kitchen cabinet",
    "a blurry photo",
]
# Cutting boards have their own check; for the sink and bin checks they are "something else".
# On the handheld recordings this changed 2 of 507 frames (clear sink / empty bin -> other).
OTHER_SCENES = OTHER + [
    "food on a cutting board",
    "someone chopping food on a cutting board",
    "a cutting board on a kitchen counter",
]

# Zone mode: skip a zone while people cover more than this share of it.
MAX_OCCLUSION = 0.3
# Auto mode: skip the frame while a person fills more than this share of it.
MAX_AUTO_OCCLUSION = 0.6


def occlusion(rect: Box, people: list[Detection]) -> float:
    """Approximate share of `rect` covered by people's boxes (overlaps counted once per box)."""
    x1, y1, x2, y2 = rect
    area = max(1.0, (x2 - x1) * (y2 - y1))
    covered = 0.0
    for det in people:
        bx1, by1, bx2, by2 = det.box
        covered += max(0.0, min(x2, bx2) - max(x1, bx1)) * max(0.0, min(y2, by2) - max(y1, by1))
    return min(1.0, covered / area)


class ZoneStateChecker:
    """Returns {zone name: is_bad} for checked sink and bin zones (or auto "... in view" names)."""

    def __init__(self, model: ZeroShotModel, window: int = 5, every: int = 5) -> None:
        self.model = model
        groups = [PROMPTS["sink"][0], PROMPTS["sink"][1], PROMPTS["bin"][0], PROMPTS["bin"][1], OTHER_SCENES]
        self._group_of = torch.tensor([g for g, prompts in enumerate(groups) for _ in prompts])
        self._n_groups = len(groups)
        self._text_emb = model.embed_text([p for prompts in groups for p in prompts])
        # Zone mode compares only one kind's bad and good prompts (indices into the embeddings).
        self._kind_groups = {"sink": (0, 1), "bin": (2, 3)}
        self.window = window
        self.every = every
        self.last_p: dict[str, float] = {}  # latest P(bad) per zone, shown in the live view
        # None = "not in view" (auto mode only).
        self._history: dict[str, deque[bool | None]] = {}
        self._calls = 0

    def reset(self) -> None:
        self._history.clear()
        self.last_p.clear()
        self._calls = 0

    def _group_probs(self, crops: list[np.ndarray], kinds: list[str] | None = None) -> torch.Tensor:
        """Probability per prompt group for each crop; with `kinds`, only that kind's bad/good prompts."""
        groups = torch.zeros(len(crops), self._n_groups)
        if kinds is None:
            return groups.index_add_(1, self._group_of, self.model.probs(crops, self._text_emb))
        for i, (crop, kind) in enumerate(zip(crops, kinds, strict=True)):
            keep = torch.isin(self._group_of, torch.tensor(self._kind_groups[kind]))
            probs = self.model.probs([crop], self._text_emb[keep.to(self._text_emb.device)])[0]
            groups[i].index_add_(0, self._group_of[keep], probs)
        return groups

    def _record(self, name: str, value: bool | None, p: float | None) -> None:
        self._history.setdefault(name, deque(maxlen=self.window)).append(value)
        if p is not None:
            self.last_p[name] = p

    def update(
        self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection], kinds: set[str]
    ) -> dict[str, bool]:
        self._calls += 1
        zones = [z for z in zone_map.zones if z.kind in kinds and z.kind in PROMPTS]
        auto = sorted(k for k in kinds & PROMPTS.keys() if not any(z.kind == k for z in zones))
        if self.every <= 1 or self._calls % self.every == 1:
            self._check_zones(image, zone_map, people, zones)
            if auto:
                self._check_whole_frame(image, zone_map, people, auto)
        names = [z.name for z in zones] + [AUTO_ZONES[k] for k in auto]
        return {name: state for name in names if (state := self._smoothed(name)) is not None}

    def _check_zones(self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection], zones) -> None:
        crops, checked = [], []
        for zone in zones:
            rect = zone_map.rect(zone)
            x1, y1, x2, y2 = rect
            crop = image[y1:y2, x1:x2]
            if occlusion(rect, people) <= MAX_OCCLUSION and min(crop.shape[:2]) >= 32:
                crops.append(crop)
                checked.append(zone)
        if not crops:
            return
        probs = self._group_probs(crops, [z.kind for z in checked])
        for zone, g in zip(checked, probs, strict=True):
            bad, good = (g[i].item() for i in self._kind_groups[zone.kind])
            p = bad / max(1e-6, bad + good)
            self._record(zone.name, p >= 0.5, p)

    def _check_whole_frame(
        self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection], kinds: list[str]
    ) -> None:
        if occlusion((0, 0, zone_map.width, zone_map.height), people) > MAX_AUTO_OCCLUSION:
            return
        g = self._group_probs([image])[0].tolist()
        scene = {"sink": g[0] + g[1], "bin": g[2] + g[3], "other": g[4]}
        shown = max(scene, key=scene.get)
        for kind in kinds:
            bad, good = (g[i] for i in self._kind_groups[kind])
            if shown == kind:
                p = bad / max(1e-6, bad + good)
                self._record(AUTO_ZONES[kind], p >= 0.5, p)
            else:
                self._record(AUTO_ZONES[kind], None, None)

    def _smoothed(self, name: str) -> bool | None:
        """Majority over recent checks; None if never checked or mostly not in view."""
        history = self._history.get(name)
        if not history:
            return None
        seen = [v for v in history if v is not None]
        if len(seen) * 2 < len(history):
            return None
        return sum(seen) > len(seen) / 2
