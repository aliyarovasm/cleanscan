import json
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from cleanscan_edge.browser_cam import BrowserSource, LiveView, make_server
from cleanscan_edge.config import CameraConfig, RuleSettings
from cleanscan_edge.pipeline import Checks, run
from cleanscan_edge.rules import BoardMemory
from cleanscan_edge.types import Detection
from cleanscan_edge.zones import Zone


class FakeDetector:
    def predict(self, image: np.ndarray) -> list[Detection]:
        return [Detection(label="person", confidence=0.9, box=(90, 10, 150, 110))]


def test_browser_frames_are_analysed_and_shown(tmp_path: Path) -> None:
    whole = Zone("whole view", "prep", ((0, 0), (1, 0), (1, 1), (0, 1)))
    sink = Zone("sink", "sink", ((0, 0), (0.3, 0), (0.3, 1), (0, 1)))
    cam = CameraConfig(name="Browser cam", zones=[sink, whole], rules=RuleSettings(persist_s=0))
    source, view = BrowserSource(), LiveView()
    server = make_server(source, view, cam.name, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    result = {}
    worker = threading.Thread(
        target=lambda: result.update(stats=run(source, FakeDetector(), tmp_path, cam, on_frame=view.on_frame))
    )
    worker.start()
    try:
        assert b"Start camera" in urlopen(base + "/").read()
        jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))[1].tobytes()
        for _ in range(4):
            assert urlopen(Request(base + "/frame", data=jpeg, method="POST"), timeout=10).read() == b"ok"
        status = json.loads(urlopen(base + "/status").read())
        assert status["version"] == 4 and "1 people in view" in status["status"]
        assert any("without washing hands" in a for a in status["alerts"])
        assert cv2.imdecode(np.frombuffer(urlopen(base + "/latest.jpg").read(), np.uint8), 1).shape == (
            120,
            160,
            3,
        )
    finally:
        source.stopped.set()
        worker.join(timeout=5)
        server.shutdown()
    assert result["stats"].frames == 4
    assert (tmp_path / "summary.json").exists() and not list(tmp_path.glob("*.mp4"))


class DishesEverywhere:
    """Stand-in zone checker: every checked zone looks bad."""

    def __init__(self) -> None:
        self.last_p: dict[str, float] = {}
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def update(self, image, zone_map, people, kinds):
        return {z.name: True for z in zone_map.zones if z.kind in kinds}


def test_zone_drawn_in_page_is_checked(tmp_path: Path) -> None:
    rules = RuleSettings(require_handwash_before_prep=False, check_sink_clear=True, sink_clear_max_s=0)
    cam = CameraConfig(name="Browser cam", rules=rules)
    source, view = BrowserSource(), LiveView(cam.zones)
    server = make_server(source, view, cam.name, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    zones = DishesEverywhere()
    worker = threading.Thread(
        target=lambda: run(
            source,
            FakeDetector(),
            tmp_path,
            cam,
            Checks(zones=zones),
            on_frame=view.on_frame,
            zone_updates=view.zone_updates,
        )
    )
    worker.start()
    try:
        jpeg = cv2.imencode(".jpg", np.full((120, 160, 3), 128, np.uint8))[1].tobytes()
        post = lambda path, data: urlopen(Request(base + path, data=data, method="POST"), timeout=10).read()  # noqa: E731
        post("/frame", jpeg)
        assert json.loads(urlopen(base + "/status").read())["zones"] == []
        assert post("/zones", json.dumps({"kind": "sink", "rect": [0.0, 0.5, 0.4, 1.0]}).encode()) == b"ok"
        post("/frame", jpeg)
        status = json.loads(urlopen(base + "/status").read())
        assert status["zones"] == [{"name": "my sink", "kind": "sink"}]
        assert "my sink: not cleared" in status["status"]
        assert any("Sink not cleared" in a for a in status["alerts"])
        assert zones.resets == 1
        with pytest.raises(HTTPError):
            post("/zones", json.dumps({"kind": "sink", "rect": [0.1, 0.1, 0.11, 0.11]}).encode())
        post("/zones", json.dumps({"reset": True}).encode())
        post("/frame", jpeg)
        assert json.loads(urlopen(base + "/status").read())["zones"] == []
    finally:
        source.stopped.set()
        worker.join(timeout=5)
        server.shutdown()


def test_forget_boards_button_clears_the_memory(tmp_path: Path) -> None:
    memory = BoardMemory(tmp_path / "board_colours.json")
    memory.assign("red", "raw_meat")
    view = LiveView(boards=memory)
    server = make_server(BrowserSource(), view, "cam", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/zones"
        body = json.dumps({"forget_boards": True}).encode()
        assert urlopen(Request(url, data=body, method="POST"), timeout=10).read() == b"ok"
    finally:
        server.shutdown()
    assert memory.assigned == {} and BoardMemory(tmp_path / "board_colours.json").assigned == {}
