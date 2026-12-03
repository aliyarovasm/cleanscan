"""Cutting-board check: which colour board is in use, and for what food?

Kitchens keep a separate board per food group (for example red for raw meat,
green for vegetables) so bacteria from raw meat never reach food that is eaten
without cooking. Colour codes differ between countries and kitchens, so
CleanScan does not assume one: the rules engine remembers what each colour is
first used for (rules.BoardMemory) and flags a later use for food it is not for.

This module only reads the picture: the board's colour and the food on it,
both zero-shot with the shared image-text model. Colour is asked jointly with
the food ("chopped vegetables on a white plastic cutting board"), so the food's
own colour is not mistaken for the board's. Boards are read in a "board" zone,
or, with no such zone, in the whole picture when it shows a cutting board (auto
mode, for a handheld camera). Measured in ml/EVAL.md.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np

from cleanscan_edge.detectors.zero_shot import ZeroShotModel
from cleanscan_edge.detectors.zone_state import OTHER
from cleanscan_edge.types import Detection
from cleanscan_edge.zones import AUTO_ZONES, ZoneMap

BOARD_COLOURS = {
    "red": "red plastic",
    "blue": "blue plastic",
    "green": "green plastic",
    "yellow": "yellow plastic",
    "white": "white plastic",
    "wood": "wooden",
    "purple": "purple plastic",
    "black": "black",
}
# Short food phrases for the joint colour prompts.
FOOD_PHRASES = {
    "raw_meat": "raw red meat",
    "raw_poultry": "raw chicken",
    "raw_fish": "a raw fish",
    "vegetables": "chopped vegetables",
    "bread": "bread",
    "cheese": "cheese",
    "cooked": "cooked food",
}

# Keys match rules.FOOD_NAMES.
FOODS: dict[str, list[str]] = {
    "raw_meat": ["raw red meat on a cutting board", "a raw steak being cut", "raw pork on a chopping board"],
    "raw_poultry": ["raw chicken on a cutting board", "a raw chicken breast being cut"],
    "raw_fish": ["a raw fish on a cutting board", "a raw salmon fillet on a chopping board"],
    "vegetables": [
        "chopped vegetables on a cutting board",
        "fresh vegetables being cut",
        "fruit on a cutting board",
        "herbs being chopped",
    ],
    "bread": ["bread on a cutting board", "a loaf of bread being sliced"],
    "cheese": ["cheese on a cutting board", "slices of cheese on a board"],
    "cooked": ["cooked food on a cutting board", "a cooked dish served on a wooden board"],
}
# Nothing on the board: no food to judge, so no reading.
EMPTY = [
    "an empty cutting board",
    "a clean cutting board with nothing on it",
    "a cutting board with only a knife on it",
]
# Auto mode: does the picture show a cutting board at all?
BOARD_SCENE = [
    "food on a cutting board",
    "someone chopping food on a cutting board",
    "a cutting board on a kitchen counter",
]
NOT_BOARD = OTHER + ["a kitchen sink", "a trash bin", "a plate of food on a table", "a person's face"]


@dataclass(frozen=True, slots=True)
class BoardReading:
    colour: str
    food: str | None  # None: the board is empty, or the food cannot be told


def _grouped(model: ZeroShotModel, groups: list[list[str]]) -> tuple[object, list[int]]:
    """Embed groups of prompts at once; returns the embeddings and each group's end index."""
    ends, n = [], 0
    for g in groups:
        n += len(g)
        ends.append(n)
    return model.embed_text([p for g in groups for p in g]), ends


def _group_probs(probs: np.ndarray, ends: list[int]) -> np.ndarray:
    starts = [0, *ends[:-1]]
    return np.stack([probs[:, s:e].sum(axis=1) for s, e in zip(starts, ends, strict=True)], axis=1)


class BoardClassifier:
    """Reads board colour and food from crops (or whole pictures) of a cutting board."""

    def __init__(self, model: ZeroShotModel) -> None:
        self.model = model
        self.colours = list(BOARD_COLOURS)
        self.foods = list(FOODS)
        # One group per colour: that colour board with each food on it, or empty.
        self._colour_emb, self._colour_ends = _grouped(
            model,
            [
                [f"{food} on a {board} cutting board" for food in FOOD_PHRASES.values()]
                + [f"an empty {board} cutting board"]
                for board in BOARD_COLOURS.values()
            ],
        )
        self._food_emb, self._food_ends = _grouped(model, [*FOODS.values(), EMPTY])
        self._scene_emb, self._scene_ends = _grouped(model, [BOARD_SCENE, NOT_BOARD])

    def read(self, crops: list[np.ndarray]) -> list[BoardReading]:
        if not crops:
            return []
        emb = self.model.embed_images(crops)
        colour = _group_probs(
            self.model.probs_from_embeddings(emb, self._colour_emb).numpy(), self._colour_ends
        )
        food = _group_probs(self.model.probs_from_embeddings(emb, self._food_emb).numpy(), self._food_ends)
        readings = []
        for c, f in zip(colour.argmax(axis=1), food.argmax(axis=1), strict=True):
            readings.append(BoardReading(self.colours[c], self.foods[f] if f < len(self.foods) else None))
        return readings

    def shows_board(self, images: list[np.ndarray]) -> list[bool]:
        """Auto mode gate: is the picture mainly a cutting board?"""
        emb = self.model.embed_images(images)
        p = _group_probs(self.model.probs_from_embeddings(emb, self._scene_emb).numpy(), self._scene_ends)
        return (p[:, 0] > 0.5).tolist()


def dominant_colour(image: np.ndarray) -> str:
    """Baseline for ml/eval_boards.py: name the largest colour cluster of the picture."""
    small = cv2.resize(image, (64, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centres = cv2.kmeans(hsv, 4, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    h, s, v = centres[np.bincount(labels.ravel()).argmax()]
    if v < 60:
        return "black"
    if s < 45:
        return "white" if v > 140 else "black"
    if h < 6 or h >= 165:
        return "red"
    if h < 22:
        return "wood"  # orange-brown hues: natural wood
    if h < 35:
        return "yellow"
    if h < 85:
        return "green"
    if h < 130:
        return "blue"
    return "purple"


class BoardChecker:
    """Smoothed board readings per board zone (or "board in view" in auto mode).

    `update()` returns {zone name: BoardReading or None}. A reading counts only
    if it is the same colour and food in most of the last `window` checks.
    Unlike sink and bin zones, people at the board are expected (they are
    using it), so a board is read even when hands cover part of it.
    """

    def __init__(self, model: ZeroShotModel, window: int = 5, every: int = 5) -> None:
        self.classifier = BoardClassifier(model)
        self.window = window
        self.every = every
        self._history: dict[str, deque[BoardReading | None]] = {}
        self._calls = 0

    def reset(self) -> None:
        self._history.clear()
        self._calls = 0

    def update(
        self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection]
    ) -> dict[str, BoardReading | None]:
        self._calls += 1
        if self.every <= 1 or self._calls % self.every == 1:
            zones = [z for z in zone_map.zones if z.kind == "board"]
            if zones:
                crops, names = [], []
                for zone in zones:
                    x1, y1, x2, y2 = (int(v) for v in zone_map.rect(zone))
                    crop = image[y1:y2, x1:x2]
                    if min(crop.shape[:2]) >= 32:
                        crops.append(crop)
                        names.append(zone.name)
                for name, reading in zip(names, self.classifier.read(crops), strict=True):
                    self._record(name, reading)
            else:
                name = AUTO_ZONES["board"]
                shows = self.classifier.shows_board([image])[0]
                self._record(name, self.classifier.read([image])[0] if shows else None)
        return {name: self._smoothed(name) for name in self._history}

    def _record(self, name: str, reading: BoardReading | None) -> None:
        if reading is not None and reading.food is None:
            reading = None
        self._history.setdefault(name, deque(maxlen=self.window)).append(reading)

    def _smoothed(self, name: str) -> BoardReading | None:
        history = self._history[name]
        reading, count = Counter(history).most_common(1)[0]
        return reading if count > len(history) / 2 else None
