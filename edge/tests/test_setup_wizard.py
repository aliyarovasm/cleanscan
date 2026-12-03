"""The setup page's server, with fake Telegram, camera and zone finder. Nothing leaves the machine."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from cleanscan_edge.config import load_config
from cleanscan_edge.detectors.zone_finder import FoundZone, zone_at
from cleanscan_edge.discover import Connection
from cleanscan_edge.setup_wizard import Wizard, build_config, make_server, read_env, update_env, write_config

TOKEN = "123456789:AAEexampleexampleexampleexample12345"
SINK_BOX = [0.1, 0.4, 0.3, 0.7]
BIN_BOX = [0.8, 0.6, 0.95, 0.95]
WEAK_SINK = (0.5, 0.1, 0.7, 0.3)  # below the usual threshold: no number, but a tap finds it


def test_env_update_keeps_other_lines_and_is_private(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# my settings\nHF_TOKEN=abc\nTELEGRAM_CHAT_ID=1\n")
    update_env(env, {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42"})
    assert (
        env.read_text() == f"# my settings\nHF_TOKEN=abc\nTELEGRAM_CHAT_ID=42\nTELEGRAM_BOT_TOKEN={TOKEN}\n"
    )
    assert env.stat().st_mode & 0o777 == 0o600
    assert read_env(env)["TELEGRAM_CHAT_ID"] == "42"


def test_saved_config_loads_with_the_owners_answers(tmp_path):
    config = build_config(
        "Main kitchen", "rtsp://admin:pw@10.0.0.5/stream1", {"check_gloves": True}, 30, SINK_BOX, [BIN_BOX]
    )
    path = write_config(config, tmp_path / "cameras")
    assert path.name == "main-kitchen.yaml" and path.stat().st_mode & 0o777 == 0o600
    cam = load_config(path)
    assert cam.source == "rtsp://admin:pw@10.0.0.5/stream1"
    assert [(z.name, z.kind) for z in cam.zones] == [
        ("hand-wash sink", "sink"),
        ("bin", "bin"),
        ("whole view", "prep"),
    ]
    assert cam.zones[0].polygon[0] == (0.1, 0.4)
    # Head covering, sink and bin checks are on unless the owner unticks them; gloves only when ticked.
    assert cam.rules.check_head_covering and cam.rules.check_sink_clear and cam.rules.check_bin_full
    assert cam.rules.check_gloves is True and cam.rules.check_boards is False
    assert cam.rules.handwash_every_s == 1800


def test_checks_without_their_zone_are_turned_off():
    config = build_config(
        "Back", "clip.mp4", {"check_sink_clear": True, "check_bin_full": True}, 60, None, []
    )
    assert config["zones"] == []
    assert config["rules"]["check_sink_clear"] is False
    assert config["rules"]["check_bin_full"] is False
    assert config["rules"]["handwash_every_s"] is None  # no sink in view: no wash schedule
    with pytest.raises(ValueError):
        build_config("x", "y", {}, None, [0.1, 0.1, 0.105, 0.5], [])


def test_a_tap_becomes_a_zone():
    candidates = [
        FoundZone("sink", (0.2, 0.2, 0.4, 0.4), 0.08),
        FoundZone("sink", (0.25, 0.25, 0.35, 0.35), 0.12),  # the better box wins
        FoundZone("sink", (0.0, 0.0, 0.9, 0.9), 0.3),  # most of the picture: not a sink
        FoundZone("bin", (0.2, 0.2, 0.4, 0.4), 0.5),  # a box of the other kind
    ]
    assert zone_at(0.3, 0.3, "sink", candidates, 16 / 9) == (0.25, 0.25, 0.35, 0.35)
    assert zone_at(0.21, 0.21, "sink", candidates, 16 / 9) == (0.2, 0.2, 0.4, 0.4)
    # Nothing under the tap: a square around it, kept inside the picture.
    assert zone_at(0.8, 0.5, "sink", candidates, 16 / 9) == (0.744, 0.4, 0.856, 0.6)
    assert zone_at(0.99, 0.01, "bin", [], 16 / 9) == pytest.approx((0.8875, 0.0, 1.0, 0.2), abs=1e-3)


class FakeFinder:
    threshold = 0.2

    def boxes(self, image, threshold):
        assert threshold < self.threshold  # one pass at the tap threshold serves both
        return [
            FoundZone("sink", tuple(SINK_BOX), 0.6),
            FoundZone("bin", tuple(BIN_BOX), 0.4),
            FoundZone("sink", WEAK_SINK, 0.1),
        ]


@pytest.fixture
def page(tmp_path):
    sent = []

    def telegram(token, method, fields=None):
        sent.append((method, fields))
        if token != TOKEN:
            return {"ok": False, "error_code": 401}
        return {
            "getMe": {
                "ok": True,
                "result": {"first_name": "Kitchen alerts", "username": "kitchen_alerts_bot"},
            },
            "getUpdates": {
                "ok": True,
                "result": [{"update_id": 1, "message": {"chat": {"id": 42, "first_name": "Ann"}}}],
            },
            "sendMessage": {"ok": True, "result": {}},
        }[method]

    def connect(address, user, password):
        if password != "pw":
            raise ValueError("The camera refused the user name or password.")
        return Connection(
            f"rtsp://{user}:{password}@{address}:554/stream1", np.zeros((90, 160, 3), np.uint8), "onvif"
        )

    wizard = Wizard(
        tmp_path / ".env",
        tmp_path / "cameras",
        telegram=telegram,
        find_cameras=lambda: [],
        connect=connect,
        zone_finder=FakeFinder,
    )
    server = make_server(wizard, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    def call(path, body=None, headers=None):
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                data = response.read()
                return response.status, json.loads(data) if path != "/api/frame.jpg" else data
        except urllib.error.HTTPError as error:
            text = error.read()
            return error.code, json.loads(text) if text.startswith(b"{") else text

    yield call, tmp_path, sent
    server.shutdown()
    server.server_close()


def test_whole_setup_through_the_page(page):
    call, tmp, sent = page
    assert call("/api/state")[1]["telegram"] is False

    assert call("/api/telegram/token", {"token": "nonsense"})[0] == 400
    status, bot = call("/api/telegram/token", {"token": TOKEN})
    assert status == 200 and bot["link"] == "https://t.me/kitchen_alerts_bot"
    assert call("/api/telegram/chats", {})[1]["chats"] == [{"id": "42", "name": "Ann"}]
    call("/api/telegram/save", {"chat_id": "42"})
    assert read_env(tmp / ".env") == {"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": "42"}
    assert call("/api/state")[1]["telegram"] is True
    assert not any(method == "sendMessage" for method, _ in sent)  # nothing is sent unless asked

    status, error = call("/api/camera", {"address": "10.0.0.5", "user": "admin", "password": "bad"})
    assert status == 400 and "refused" in error["error"]
    status, cam = call("/api/camera", {"address": "10.0.0.5", "user": "admin", "password": "pw"})
    assert cam["uri"] == "rtsp://admin:***@10.0.0.5:554/stream1"  # the password never goes back to the page
    assert call("/api/frame.jpg")[1][:2] == b"\xff\xd8"
    zones = call("/api/zones/find", {})[1]["zones"]
    assert [z["kind"] for z in zones] == ["sink", "bin"]  # the weak sink gets no number

    # The owner taps a sink CleanScan did not number: the weak box under the tap becomes the zone.
    assert call("/api/zones/tap", {"kind": "sink", "x": 0.6, "y": 0.2})[1]["box"] == list(WEAK_SINK)
    assert call("/api/zones/tap", {"kind": "bin", "x": 1.5, "y": 0.2})[0] == 400

    answers = {
        "name": "Main kitchen",
        "checks": {"check_head_covering": True, "check_sink_clear": True, "check_bin_full": True},
        "wash_every_min": "60",
        "hand_sink": zones[0]["box"],
        "bins": [],
    }
    status, saved = call("/api/save", answers)
    assert status == 200 and saved["command"].endswith("--config " + saved["path"])
    cam = load_config(tmp / "cameras" / "main-kitchen.yaml")
    assert cam.source == "rtsp://admin:pw@10.0.0.5:554/stream1"
    assert [z.kind for z in cam.zones] == ["sink", "prep"]
    assert cam.rules.handwash_every_s == 3600 and cam.rules.check_bin_full is False
    assert call("/api/state")[1]["saved"] == ["main-kitchen"]

    assert call("/api/telegram/test", {})[1] == {"sent": True}


def test_other_websites_are_refused(page):
    call, _, _ = page
    assert call("/api/state", headers={"Host": "evil.example:80"})[0] == 403
    assert call("/api/telegram/test", {}, headers={"Origin": "https://evil.example"})[0] == 403
    assert call("/api/telegram/test", {}, headers={"Content-Type": "text/plain"})[0] == 403
