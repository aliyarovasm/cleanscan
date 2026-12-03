import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from cleanscan_edge.alerts import read_events
from cleanscan_edge.config import CameraConfig, RuleSettings
from cleanscan_edge.ingest import FrameSource
from cleanscan_edge.pipeline import Checks, run
from cleanscan_edge.report import build_report
from cleanscan_edge.types import Detection
from cleanscan_edge.zones import Zone


class FakeDetector:
    """Returns one fixed 'person' box per frame so the pipeline runs without a model."""

    def predict(self, image: np.ndarray) -> list[Detection]:
        return [Detection(label="person", confidence=0.9, box=(90, 10, 150, 110))]


PREP = Zone("counter", "prep", ((0.5, 0), (1, 0), (1, 1), (0.5, 1)))
# The hand-wash rules need a sink zone; the fake person never reaches it.
SINK = Zone("sink", "sink", ((0, 0), (0.3, 0), (0.3, 1), (0, 1)))


def test_run_without_output(synthetic_video: Path) -> None:
    stats = run(FrameSource(str(synthetic_video), sample_fps=10), FakeDetector())
    assert stats.frames == 20
    assert stats.people == 1


def test_run_writes_events_snapshots_and_report_but_no_video(synthetic_video: Path, tmp_path: Path) -> None:
    cfg = CameraConfig(name="Test cam", zones=[SINK, PREP], rules=RuleSettings(persist_s=0.5, cooldown_s=60))
    out = tmp_path / "cam"
    stats = run(FrameSource(str(synthetic_video), sample_fps=5), FakeDetector(), out, cfg)

    assert stats.frames == 10
    assert stats.alerts == {"no_handwash_before_prep": 1}
    assert not list(out.glob("*.mp4"))

    events = read_events(out / "events.jsonl")
    assert len(events) == 1 and events[0]["camera"] == "Test cam"
    assert (out / events[0]["snapshot"]).exists()

    summary = json.loads((out / "summary.json").read_text())
    assert summary["people_seen"] == 1 and summary["alerts"] == {"no_handwash_before_prep": 1}

    page = build_report([out], tmp_path / "report.html").read_text()
    assert "Test cam" in page and "data:image/jpeg;base64," in page


def test_save_video_draws_every_frame(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "clip"
    run(FrameSource(str(synthetic_video), sample_fps=5), FakeDetector(), out, save_video=True)
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 10
    cap.release()


class AlwaysBad:
    """Stands in for the model-based checks: every person and zone looks bad."""

    last_p: dict[str, float] = {}

    def reset(self) -> None:
        pass

    def update(self, image, *args):
        if len(args) == 1:  # person check: (people)
            return {d.track_id: True for d in args[0] if d.track_id is not None}
        zone_map, _people, kinds = args
        return {z.name: True for z in zone_map.zones if z.kind in kinds}


def test_gloves_sink_and_bin_alerts(synthetic_video: Path, tmp_path: Path) -> None:
    zones = [
        PREP,
        Zone("wash-up sink", "sink", ((0, 0.6), (0.3, 0.6), (0.3, 1), (0, 1))),
        Zone("bin", "bin", ((0, 0), (0.3, 0), (0.3, 0.3), (0, 0.3))),
    ]
    rules = RuleSettings(
        persist_s=0.5,
        require_handwash_before_prep=False,
        check_gloves=True,
        check_sink_clear=True,
        sink_clear_max_s=1,
        check_bin_full=True,
        bin_full_persist_s=1,
    )
    cfg = CameraConfig(name="Checks cam", zones=zones, rules=rules)
    fake = AlwaysBad()
    out = tmp_path / "checks"
    stats = run(
        FrameSource(str(synthetic_video), sample_fps=5),
        FakeDetector(),
        out,
        cfg,
        Checks(gloves=fake, zones=fake),
    )
    assert stats.alerts == {"no_gloves": 1, "sink_not_cleared": 1, "bin_full": 1}
    zone_events = [e for e in read_events(out / "events.jsonl") if e["track_id"] is None]
    assert {e["zone"] for e in zone_events} == {"wash-up sink", "bin"}
    page = build_report([out], tmp_path / "report.html").read_text()
    assert "zone bin" in page and "gloves" in page


class StopAfter(FakeDetector):
    """Simulates pressing Ctrl+C during a live run."""

    def __init__(self, frames: int) -> None:
        self.left = frames

    def predict(self, image: np.ndarray) -> list[Detection]:
        if self.left == 0:
            raise KeyboardInterrupt
        self.left -= 1
        return super().predict(image)


class FakeBoards:
    """Raw meat on the red board for the first 5 checks, then vegetables on the same board."""

    def __init__(self, foods: list[str]) -> None:
        self.foods = foods
        self.calls = 0

    def reset(self) -> None:
        pass

    def update(self, image, zone_map, people):
        self.calls += 1
        food = self.foods[min(len(self.foods) - 1, (self.calls - 1) // 5)]
        return {"board in view": SimpleNamespace(colour="red", food=food)}


def test_cutting_board_learned_then_cross_contamination(synthetic_video: Path, tmp_path: Path) -> None:
    rules = RuleSettings(board_persist_s=0.2, require_handwash_before_prep=False, check_boards=True)
    cfg = CameraConfig(name="Board cam", rules=rules)
    out = tmp_path / "cam"
    run(
        FrameSource(str(synthetic_video), sample_fps=5),
        FakeDetector(),
        out,
        cfg,
        Checks(boards=FakeBoards(["raw_meat", "vegetables"])),
    )

    events = read_events(out / "events.jsonl")
    assert [e["type"] for e in events] == ["board_assigned", "cross_contamination"]
    assert all((out / e["snapshot"]).exists() for e in events)
    assert "alert_id" not in events[0] and "alert_id" in events[1]  # only violations get buttons
    assert json.loads((out / "board_colours.json").read_text()) == {"red": "raw_meat"}
    assert json.loads((out / "summary.json").read_text())["boards"] == {"red": "raw_meat"}
    page = build_report([out], tmp_path / "report.html").read_text()
    assert "Cutting boards" in page and "raw meat" in page

    # Next run: the board is remembered, so vegetables on it alert straight away.
    run(
        FrameSource(str(synthetic_video), sample_fps=5),
        FakeDetector(),
        out,
        cfg,
        Checks(boards=FakeBoards(["vegetables"])),
    )
    assert [e["type"] for e in read_events(out / "events.jsonl")] == ["cross_contamination"]


def test_ctrl_c_still_saves_video_and_summary(synthetic_video: Path, tmp_path: Path) -> None:
    out = tmp_path / "live"
    stats = run(FrameSource(str(synthetic_video), sample_fps=10), StopAfter(4), out, save_video=True)
    assert stats.frames == 4
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
    cap.release()
    assert (out / "summary.json").exists()


def test_live_sources_are_recognised() -> None:
    assert FrameSource("0").is_live
    assert FrameSource("rtsp://192.168.1.10:554/stream").is_live
    assert not FrameSource("samples/clip.mp4").is_live


def test_close_up_faces_are_fully_pixelated() -> None:
    from cleanscan_edge.annotate import blur_box, head_box

    standing = (100, 50, 160, 500)  # whole body visible in a 720 px frame: top 22% only
    assert blur_box(standing, 720) == head_box(standing)
    close_up = (260, 177, 836, 713)  # head and shoulders, box stops just short of the bottom
    x1, y1, x2, y2 = blur_box(close_up, 720)
    assert (x1, y1, x2) == (260, 177, 836)
    assert y2 - y1 > 0.75 * (713 - 177)  # most of the box: the whole face, not just the hair
