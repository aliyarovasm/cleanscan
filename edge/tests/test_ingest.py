from pathlib import Path

import pytest

from cleanscan_edge import ingest
from cleanscan_edge.ingest import FrameSource


def test_samples_at_requested_rate(synthetic_video: Path) -> None:
    frames = list(FrameSource(str(synthetic_video), sample_fps=5))
    # 20 frames at 10 fps sampled at 5 fps -> every 2nd frame.
    assert [f.index for f in frames] == list(range(0, 20, 2))
    assert frames[1].timestamp_s == pytest.approx(0.2)
    assert frames[0].image.shape == (120, 160, 3)


def test_max_frames_stops_early(synthetic_video: Path) -> None:
    assert len(list(FrameSource(str(synthetic_video), sample_fps=10, max_frames=3))) == 3


def test_effective_fps(synthetic_video: Path) -> None:
    assert FrameSource(str(synthetic_video), sample_fps=5).effective_fps == pytest.approx(5.0)


def test_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        list(FrameSource(str(tmp_path / "nope.mp4")))


class FakeCapture:
    """Fails to open until `opens_after` attempts, like a webcam waiting for permission."""

    attempts = 0

    def __init__(self, opens_after: int) -> None:
        FakeCapture.attempts += 1
        self.ok = FakeCapture.attempts > opens_after

    def isOpened(self) -> bool:  # noqa: N802 (OpenCV name)
        return self.ok

    def release(self) -> None:
        pass


def test_webcam_waits_for_permission(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeCapture.attempts = 0
    monkeypatch.setattr(ingest, "open_capture", lambda uri: FakeCapture(opens_after=2))
    assert ingest.open_webcam("0", wait_s=5, poll_s=0).isOpened()
    assert FakeCapture.attempts == 3


def test_webcam_gives_up_with_help(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeCapture.attempts = 0
    monkeypatch.setattr(ingest, "open_capture", lambda uri: FakeCapture(opens_after=10**6))
    monkeypatch.setattr(ingest, "CAMERA_WAIT_S", 0.01)
    with pytest.raises(FileNotFoundError, match="Privacy & Security"):
        list(FrameSource("0"))


def test_rejects_non_positive_fps() -> None:
    with pytest.raises(ValueError):
        FrameSource("x.mp4", sample_fps=0)
