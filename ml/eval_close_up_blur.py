"""How often the face blur on close-ups ends below the shoulders (see ml/EVAL.md).

    uv run --project edge python ml/eval_close_up_blur.py samples/*.mp4 [--review DIR]

Counts, for every person box that reaches the bottom of the picture, whether ViTPose
was sure enough of the shoulders to end the blur below them. With --review, each
frame where it did is saved pixelated, with that blur region outlined in red, so a
person can check that no face is left uncovered.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from cleanscan_edge.annotate import blur_box, cut_off_at_bottom, pixelate
from cleanscan_edge.detectors.pose import PoseEstimator
from cleanscan_edge.detectors.rtdetr import RTDetrDetector
from cleanscan_edge.ingest import FrameSource


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--review", type=Path, help="Folder for the frames to check by eye.")
    args = parser.parse_args()
    if args.review:
        args.review.mkdir(parents=True, exist_ok=True)

    detector = RTDetrDetector(threshold=0.25, classes={"person"})
    find_poses = PoseEstimator()
    print("| Clip | Close-up boxes | Blur ended below the shoulders |\n|---|---:|---:|")
    for clip in args.clips:
        close_ups = shortened = 0
        for frame in FrameSource(str(clip)):
            height = frame.image.shape[0]
            boxes = [d.box for d in detector.predict(frame.image) if d.label == "person"]
            close = [b for b in boxes if cut_off_at_bottom(b, height)]
            poses = dict(zip(close, find_poses(frame.image, close), strict=True))
            regions = [blur_box(b, height, poses.get(b)) for b in boxes]
            changed = [
                r for b, r in zip(boxes, regions, strict=True) if b in poses and r != blur_box(b, height)
            ]
            close_ups += len(close)
            shortened += len(changed)
            if args.review and changed:
                image = frame.image.copy()
                for region in regions:
                    pixelate(image, region)
                for x1, y1, x2, y2 in changed:
                    cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
                cv2.imwrite(str(args.review / f"{clip.stem}_{frame.index:05d}.jpg"), image)
        print(f"| {clip.name} | {close_ups} | {shortened} |")


if __name__ == "__main__":
    main()
