"""Cutting-board check: how well are board colour and food recognised?

    uv run --project edge python ml/fetch_data.py      # once: download images
    uv run --project edge python ml/eval_boards.py

Test set: Wikimedia Commons photos labelled by hand in ml/labels/boards.csv:
the board colour and the food on it ("empty" for an empty board), plus
photos without a cutting board ("no_board", mostly plates of food) to test
the auto-mode gate. Board colour is read two ways: zero-shot prompts, and
the dominant pixel colour (a classic computer vision baseline). The colour
prompts were designed on this same set (separate colour prompts: 46/59;
joint colour-and-food prompts, now used: see results.json), so the colour
numbers are somewhat optimistic.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import cv2

from cleanscan_edge.detectors.boards import BoardClassifier, dominant_colour
from cleanscan_edge.detectors.zero_shot import ZeroShotModel
from cleanscan_edge.rules import food_group

ROOT = Path(__file__).resolve().parent.parent


def score(pred: list, truth: list) -> str:
    return f"{sum(p == t for p, t in zip(pred, truth, strict=True))}/{len(truth)}"


def main() -> None:
    rows = list(csv.DictReader((ROOT / "ml/labels/boards.csv").open()))
    images = [cv2.imread(str(ROOT / "data" / r["path"])) for r in rows]
    classifier = BoardClassifier(ZeroShotModel())
    shows = classifier.shows_board(images)

    boards = [i for i, r in enumerate(rows) if r["food"] != "no_board"]
    readings = classifier.read([images[i] for i in boards])
    truth_colour = [rows[i]["color"] for i in boards]
    truth_food = [rows[i]["food"] for i in boards]
    colour = [r.colour for r in readings]
    pixels = [dominant_colour(images[i]) for i in boards]
    food = [r.food or "empty" for r in readings]

    coloured = [k for k, c in enumerate(truth_colour) if c not in {"wood", "white"}]
    in_use = [k for k, f in enumerate(truth_food) if f != "empty"]
    empty = [k for k, f in enumerate(truth_food) if f == "empty"]
    group = [food_group(food[k]) if food[k] != "empty" else "empty" for k in in_use]
    results = {
        "photos_with_board": len(boards),
        "colour": {
            "zero_shot": score(colour, truth_colour),
            "zero_shot_coloured_boards": score(
                [colour[k] for k in coloured], [truth_colour[k] for k in coloured]
            ),
            "dominant_pixels": score(pixels, truth_colour),
            "dominant_pixels_coloured_boards": score(
                [pixels[k] for k in coloured], [truth_colour[k] for k in coloured]
            ),
            "confusions": Counter(
                f"{t} -> {p}" for p, t in zip(colour, truth_colour, strict=True) if p != t
            ).most_common(),
        },
        "food": {
            "exact_food": score([food[k] for k in in_use], [truth_food[k] for k in in_use]),
            "raw_or_ready_to_eat": score(group, [food_group(truth_food[k]) for k in in_use]),
            "wrong_group": sum(
                g not in {"empty", food_group(truth_food[k])} for g, k in zip(group, in_use, strict=True)
            ),
            "read_as_empty": sum(g == "empty" for g in group),
            "empty_boards_recognised": score([food[k] for k in empty], ["empty"] * len(empty)),
            "confusions": Counter(
                f"{t} -> {p}" for p, t in zip(food, truth_food, strict=True) if p != t
            ).most_common(),
        },
        "auto_mode_gate": {
            "boards_recognised": score([shows[i] for i in boards], [True] * len(boards)),
            "non_boards_rejected": score(
                [shows[i] for i, r in enumerate(rows) if r["food"] == "no_board"],
                [False] * (len(rows) - len(boards)),
            ),
        },
    }
    print(json.dumps(results, indent=2, ensure_ascii=False))
    out = ROOT / "ml/results.json"
    all_results = json.loads(out.read_text()) if out.exists() else {}
    all_results["boards"] = results
    out.write_text(json.dumps(all_results, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
