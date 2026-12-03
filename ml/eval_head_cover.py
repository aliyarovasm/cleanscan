"""Evaluate zero-shot head-covering models on the hand-labelled demo clips.

    uv run --project edge python ml/eval_head_cover.py [model_id ...]

Runs the same detector, tracker and head crops as the pipeline, then scores
every crop of every labelled person. "Violation" means a bare head, so
recall = share of bare-head crops flagged, false-alarm rate = share of
covered-head crops wrongly flagged.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import yaml

from cleanscan_edge.detectors.person_checks import (
    DEFAULT_MODEL,
    HeadCoverClassifier,
    head_crop,
)
from cleanscan_edge.detectors.rtdetr import RTDetrDetector
from cleanscan_edge.ingest import FrameSource
from cleanscan_edge.tracking import IoUTracker

ROOT = Path(__file__).resolve().parent.parent


def collect_crops(labels: dict) -> list[tuple[str, int, bool, object]]:
    """Return (clip, track_id, is_bare, crop) for every usable crop of a labelled person."""
    detector = RTDetrDetector(threshold=0.25, classes={"person"})
    crops = []
    for clip, tracks in labels.items():
        tracker = IoUTracker()
        for frame in FrameSource(str(ROOT / "samples" / f"{clip}.mp4")):
            for det in tracker.update(detector.predict(frame.image)):
                label = tracks.get(det.track_id)
                crop = head_crop(frame.image, det)
                if label is not None and crop is not None:
                    crops.append((clip, det.track_id, label == "bare", crop))
    return crops


def evaluate(model_id: str, crops: list) -> dict:
    clf = HeadCoverClassifier(model_id)
    p_covered = []
    for i in range(0, len(crops), 16):
        p_covered += clf.p_covered([c[3] for c in crops[i : i + 16]])
    tp = fp = fn = tn = 0
    votes: dict[tuple[str, int], list[bool]] = defaultdict(list)
    truth: dict[tuple[str, int], bool] = {}
    for (clip, tid, bare, _), p in zip(crops, p_covered, strict=True):
        flagged = p < 0.5
        tp += bare and flagged
        fn += bare and not flagged
        fp += (not bare) and flagged
        tn += (not bare) and not flagged
        votes[(clip, tid)].append(flagged)
        truth[(clip, tid)] = bare
    people_ok = sum((sum(v) > len(v) / 2) == truth[k] for k, v in votes.items())
    return {
        "model": model_id,
        "crops": len(crops),
        "accuracy": (tp + tn) / len(crops),
        "recall": tp / max(1, tp + fn),
        "false_alarm": fp / max(1, fp + tn),
        "people": f"{people_ok}/{len(votes)}",
        "per_person": {f"{k[0]} #{k[1]}": f"{sum(v)}/{len(v)} flagged" for k, v in sorted(votes.items())},
    }


def main() -> None:
    models = sys.argv[1:] or [DEFAULT_MODEL]
    labels = yaml.safe_load((ROOT / "ml" / "head_cover_labels.yaml").read_text())
    crops = collect_crops(labels)
    bare = sum(c[2] for c in crops)
    print(
        f"{len(crops)} crops of {sum(len(t) for t in labels.values())} people ({bare} bare, {len(crops) - bare} covered)\n"
    )
    print(f"{'model':40} {'accuracy':>9} {'recall':>8} {'false alarm':>12} {'people right':>13}")
    for model_id in models:
        r = evaluate(model_id, crops)
        print(
            f"{r['model']:40} {r['accuracy']:9.0%} {r['recall']:8.0%} {r['false_alarm']:12.0%} {r['people']:>13}"
        )
        for person, result in r["per_person"].items():
            print(f"    {person:28} {result}")


if __name__ == "__main__":
    main()
