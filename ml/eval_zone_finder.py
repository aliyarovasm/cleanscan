"""Evaluate finding sinks and bins in a camera picture (detectors/zone_finder.py).

    uv run --project edge python ml/eval_zone_finder.py --fetch    # download the kitchen clips
    uv run --project edge python ml/eval_zone_finder.py            # run both models, write review sheets
    uv run --project edge python ml/eval_zone_finder.py --summary  # score against the labels

Test data:
- Kitchen scenes: the middle frame of 27 Pexels kitchen clips filmed wide enough
  to show a whole person (ml/labels/kitchen_clips.csv) and of the 3 demo kitchens.
  The sinks and bins in each frame are labelled in ml/labels/zone_scenes.csv;
  the review sheets show every detection for checking those labels.
- Sink photos: the 44 hand-labelled Wikimedia Commons sinks (ml/labels/sink.csv).
- Bin photos: the 74 real bins of the waste-bin dataset (data/manifest.csv,
  from ml/fetch_data.py). For photos, the question is whether a sink (bin) is found.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "zone_finder"
SCENES = ROOT / "ml" / "labels" / "zone_scenes.csv"
CLIPS = ROOT / "ml" / "labels" / "kitchen_clips.csv"
CLIP_DIR = DATA / "kitchen_clips"
DEMO_CLIPS = ["kitchen_cafe_wide", "kitchen_chefs_wide", "kitchen_team_prep"]
MODELS = {"owlv2": "google/owlv2-base-patch16-ensemble", "gdino": "IDEA-Research/grounding-dino-tiny"}
COLOURS = {"sink": (219, 111, 47), "bin": (40, 160, 40)}
# OWLv2 runs once at the lowest threshold; the summary scores each threshold from the same boxes.
SWEEP = (0.1, 0.2, 0.3)


def fetch() -> None:
    """Download the Pexels kitchen clips (Pexels License) into data/kitchen_clips/."""
    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    for r in csv.DictReader(CLIPS.open()):
        path = CLIP_DIR / f"{r['id']}.mp4"
        if not path.exists():
            subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(path), r["file"]], check=True)


def scene_frames() -> dict[str, np.ndarray]:
    """Middle frame of every Pexels kitchen clip and of the demo kitchens."""
    clips = [r["id"] for r in csv.DictReader(CLIPS.open())]
    paths = {c: CLIP_DIR / f"{c}.mp4" for c in clips}
    paths |= {c: ROOT / "samples" / f"{c}.mp4" for c in DEMO_CLIPS}
    frames = {}
    for name, path in paths.items():
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // 2)
        ok, image = cap.read()
        cap.release()
        if ok:
            frames[name] = image
    return frames


def photo_sets() -> dict[str, list[Path]]:
    sinks = [DATA / r["path"] for r in csv.DictReader((ROOT / "ml/labels/sink.csv").open())]
    bins = [
        DATA / r["path"]
        for r in csv.DictReader((DATA / "manifest.csv").open())
        if r["topic"] == "bin" and r["detail"].startswith("real/")
    ]
    return {"sink": sinks, "bin": bins}


def run_models() -> None:
    from cleanscan_edge.detectors.zone_finder import ZoneFinder

    OUT.mkdir(parents=True, exist_ok=True)
    frames = scene_frames()
    photos = photo_sets()
    for short, model_id in MODELS.items():
        finder = ZoneFinder(model_id, threshold=min(SWEEP) if short == "owlv2" else None)
        scenes = {name: finder.find(image) for name, image in frames.items()}
        # Best score of the photo's own kind (0 if nothing of that kind was found).
        top = {
            kind: [
                max((z.score for z in finder.find(cv2.imread(str(p))) if z.kind == kind), default=0.0)
                for p in paths
            ]
            for kind, paths in photos.items()
        }
        result = {
            "scenes": {n: [[z.kind, list(z.box), z.score] for z in zs] for n, zs in scenes.items()},
            "photos": top,
        }
        (OUT / f"{short}.json").write_text(json.dumps(result, indent=1))
        review_sheets(short, frames, scenes)
        print(short, {k: f"{sum(s > 0 for s in v)}/{len(v)}" for k, v in top.items()})


def review_sheets(short: str, frames: dict[str, np.ndarray], scenes: dict) -> None:
    """Numbered boxes on every scene frame, 6 frames per sheet, for judging by eye."""
    tiles = []
    for name, image in frames.items():
        h, w = image.shape[:2]
        scale = 480 / max(h, w)
        tile = cv2.resize(image, (int(w * scale), int(h * scale)))
        for i, z in enumerate(scenes[name], 1):
            x1, y1, x2, y2 = (
                int(v * s) for v, s in zip(z.box, (tile.shape[1], tile.shape[0]) * 2, strict=True)
            )
            cv2.rectangle(tile, (x1, y1), (x2, y2), COLOURS[z.kind], 2)
            cv2.putText(
                tile,
                f"{i}{z.kind[0]} {z.score:.2f}",
                (x1 + 2, max(12, y1 + 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLOURS[z.kind],
                2,
            )
        canvas = np.full((500, 480, 3), 30, np.uint8)
        canvas[20 : 20 + tile.shape[0], : tile.shape[1]] = tile
        cv2.putText(canvas, name, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(canvas)
    for k in range(0, len(tiles), 6):
        chunk = tiles[k : k + 6] + [np.zeros_like(tiles[0])] * (6 - len(tiles[k : k + 6]))
        sheet = np.vstack([np.hstack(chunk[i : i + 3]) for i in (0, 3)])
        cv2.imwrite(str(OUT / f"review_{short}_{k // 6}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def _matches(box: list[float], truth: list[list[float]]) -> bool:
    return any(all(abs(a - b) <= 0.015 for a, b in zip(box, t, strict=True)) for t in truth)


def summary(thresholds: tuple[float, ...] = SWEEP) -> None:
    """Scene results against labels/zone_scenes.csv, and the photo results.

    A box counts as found when it matches a labelled sink (bin); every other box is a false one.
    """
    rows = {r["frame"]: r for r in csv.DictReader(SCENES.open())}
    result = json.loads((OUT / "owlv2.json").read_text())
    for kind in ("sink", "bin"):
        print(
            f"\n{kind}s, OWLv2, {len(rows)} kitchen scenes ({sum(int(r[kind + 's_present']) for r in rows.values())} {kind}s in them)"
        )
        for t in thresholds:
            hit = false = 0
            for frame, zones in result["scenes"].items():
                truth = [[float(v) for v in b.split()] for b in rows[frame][f"true_{kind}s"].split(";") if b]
                for z_kind, box, score in zones:
                    if z_kind == kind and score >= t:
                        if _matches(box, truth):
                            hit += 1
                        else:
                            false += 1
            photos = [s for s in result["photos"][kind] if s >= t]
            print(
                f"  threshold {t}: {hit} found, {false} false boxes; "
                f"photos with a {kind} found {len(photos)}/{len(result['photos'][kind])}"
            )
    for short in MODELS:
        if short != "owlv2":
            other = json.loads((OUT / f"{short}.json").read_text())["photos"]
            print(
                f"\n{short} at its default threshold: "
                + ", ".join(f"{k} photos {sum(s > 0 for s in v)}/{len(v)}" for k, v in other.items())
            )


if __name__ == "__main__":
    if "--fetch" in sys.argv:
        fetch()
    elif "--summary" in sys.argv:
        summary()
    else:
        run_models()
