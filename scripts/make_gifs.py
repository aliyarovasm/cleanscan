"""Make the README's GIFs from the videos that `make demo` saves.

    make demo
    uv run --project edge python scripts/make_gifs.py

Each outputs/<clip>/annotated.mp4 becomes docs/<clip>.gif, played at the
5 frames per second that CleanScan analyses.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def make_gif(video: Path, gif: Path, width: int, colours: int) -> int:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 5.0
    frames = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        height = round(image.shape[0] * width / image.shape[1])
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        rgb = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        frames.append(rgb.quantize(colors=colours, method=Image.Quantize.MEDIANCUT))
    cap.release()
    if not frames:
        raise SystemExit(f"No frames in {video}")
    frames[0].save(
        gif, save_all=True, append_images=frames[1:], duration=round(1000 / fps), loop=0, optimize=True
    )
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs", help="Where `make demo` wrote.")
    parser.add_argument("--docs", type=Path, default=ROOT / "docs", help="Where to write the GIFs.")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--colours", type=int, default=96)
    args = parser.parse_args()

    videos = sorted(args.outputs.glob("*/annotated.mp4"))
    if not videos:
        raise SystemExit(f"No videos in {args.outputs}. Run `make demo` first.")
    for video in videos:
        gif = args.docs / f"{video.parent.name}.gif"
        frames = make_gif(video, gif, args.width, args.colours)
        print(f"{gif}: {frames} frames, {gif.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
