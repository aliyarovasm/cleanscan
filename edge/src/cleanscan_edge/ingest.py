"""Read frames from a video file, RTSP stream or webcam and sample them at a target rate."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field

import cv2

from cleanscan_edge.types import Frame

DEFAULT_FPS = 25.0


CAMERA_WAIT_S = 30.0

CAMERA_HELP = (
    "Cannot open camera {uri}. On macOS: System Settings > Privacy & Security > Camera, turn on the app "
    "you run this command in (Terminal, iTerm, VS Code ...), then quit that app completely (Cmd+Q), "
    "reopen it and run the command again. Other cameras are 1, 2, ... (an iPhone is often 1). "
    "You can also record a video and pass its file path instead."
)


def open_capture(uri: str) -> cv2.VideoCapture:
    """A digit ("0", "1") means a local webcam; anything else is a file path or stream URL."""
    return cv2.VideoCapture(int(uri) if uri.isdigit() else uri)


def open_webcam(uri: str, wait_s: float | None = None, poll_s: float = 1.0) -> cv2.VideoCapture:
    """Open a webcam, waiting while macOS asks the user for camera permission.

    The first attempt triggers the permission prompt but fails at once, so keep
    retrying until the user clicks Allow or `wait_s` runs out.
    """
    wait_s = CAMERA_WAIT_S if wait_s is None else wait_s
    cap = open_capture(uri)
    deadline = time.monotonic() + wait_s
    if not cap.isOpened():
        print(
            f"  Waiting up to {wait_s:.0f} s for camera {uri}: click Allow if macOS asks for camera access ..."
        )
    while not cap.isOpened() and time.monotonic() < deadline:
        cap.release()
        time.sleep(max(0.0, min(poll_s, deadline - time.monotonic())))
        cap = open_capture(uri)
    return cap


@dataclass(slots=True)
class FrameSource:
    """Yields frames from `uri` (file path, rtsp:// URL or webcam index) at roughly `sample_fps`.

    Sampling keeps CPU/GPU load predictable: hygiene events last seconds, so
    2-5 fps is enough and lets one GPU handle several cameras.
    """

    uri: str
    sample_fps: float = 5.0
    max_frames: int | None = None
    _source_fps: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be positive")

    @property
    def is_live(self) -> bool:
        return self.uri.isdigit() or self.uri.split("://")[0] in {"rtsp", "rtsps", "http", "https"}

    def __iter__(self) -> Iterator[Frame]:
        cap = open_webcam(self.uri) if self.uri.isdigit() else open_capture(self.uri)
        if not cap.isOpened():
            if self.uri.isdigit():
                raise FileNotFoundError(CAMERA_HELP.format(uri=self.uri))
            raise FileNotFoundError(f"Cannot open video source: {self.uri}")
        try:
            # Webcams sometimes report 0 fps; fall back to a typical value.
            self._source_fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
            step = max(1, round(self._source_fps / self.sample_fps))
            index = 0
            emitted = 0
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                if index % step == 0:
                    yield Frame(index=index, timestamp_s=index / self._source_fps, image=image)
                    emitted += 1
                    if self.max_frames is not None and emitted >= self.max_frames:
                        break
                index += 1
        finally:
            cap.release()

    @property
    def effective_fps(self) -> float:
        """Frame rate of the sampled stream (used for the annotated output video)."""
        source_fps = self._source_fps
        if source_fps is None:  # not iterated yet; never reopen a live camera that is in use
            cap = open_capture(self.uri)
            try:
                source_fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS
            finally:
                cap.release()
        return source_fps / max(1, round(source_fps / self.sample_fps))
