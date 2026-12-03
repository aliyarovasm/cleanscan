import io
import json
import time
from pathlib import Path

import numpy as np
import pytest

from cleanscan_edge.alerts import AlertWriter, caption, read_feedback
from cleanscan_edge.notify import TelegramNotifier, load_dotenv, recent_chats
from cleanscan_edge.types import Event


class FakeTelegram:
    """Records requests instead of calling api.telegram.org; getUpdates returns `updates` once."""

    def __init__(self, response: dict | None = None, updates: list | None = None) -> None:
        self.requests = []
        self.response = response or {"ok": True}
        self.updates = updates or []

    def __call__(self, request, timeout: float):
        self.requests.append(request)
        if getattr(request, "full_url", "").endswith("/getUpdates"):
            updates, self.updates = self.updates, []
            return io.BytesIO(json.dumps({"ok": True, "result": updates}).encode())
        return io.BytesIO(json.dumps(self.response).encode())

    def calls(self, method: str) -> list:
        return [r for r in self.requests if r.full_url.endswith("/" + method)]


def press(alert_id: str, verdict: str, chat_id: int = 1, update_id: int = 5) -> dict:
    data = f"fb|{alert_id}|{verdict}"
    message = {"message_id": 77, "chat": {"id": chat_id}, "caption": "🚨 No hairnet"}
    return {
        "update_id": update_id,
        "callback_query": {"id": "cb1", "from": {"first_name": "Manager"}, "data": data, "message": message},
    }


def wait_for(condition, timeout_s: float = 3.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)


def test_photo_is_sent_as_multipart_with_caption() -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("TOKEN", "42", min_interval_s=0, opener=fake)
    notifier.send_photo(b"\xff\xd8jpegbytes", "No hairnet")
    notifier.close()

    assert notifier.sent == 1 and notifier.failed == 0
    req = fake.requests[0]
    assert req.full_url == "https://api.telegram.org/botTOKEN/sendPhoto"
    assert req.headers["Content-type"].startswith("multipart/form-data; boundary=")
    assert b'name="chat_id"\r\n\r\n42' in req.data
    assert b"No hairnet" in req.data and b"\xff\xd8jpegbytes" in req.data


def test_network_errors_are_counted_not_raised() -> None:
    def broken(request, timeout):
        raise OSError("offline")

    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=broken)
    notifier.send_message("hello")
    notifier.close()
    assert notifier.sent == 0 and notifier.failed == 1


def test_from_env_needs_token_and_chat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    assert TelegramNotifier.from_env() is None
    (tmp_path / ".env").write_text("# comment\nTELEGRAM_BOT_TOKEN='abc'\nTELEGRAM_CHAT_ID=7\n")
    notifier = TelegramNotifier.from_env()
    assert notifier is not None and notifier.token == "abc" and notifier.chat_id == "7"
    notifier.close()


def test_dotenv_does_not_override_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "from-env")
    env = tmp_path / ".env"
    env.write_text("TELEGRAM_CHAT_ID=from-file\n")
    load_dotenv(env)
    import os

    assert os.environ["TELEGRAM_CHAT_ID"] == "from-env"


def test_recent_chats() -> None:
    fake = FakeTelegram({"ok": True, "result": [{"message": {"chat": {"id": 99, "first_name": "Manager"}}}]})
    assert recent_chats("T", opener=fake) == {"99": "Manager"}


def test_alert_writer_sends_violation_photos_only(tmp_path: Path) -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=fake)
    writer = AlertWriter(tmp_path, "Kitchen", echo=False, notifier=notifier)
    frame = np.zeros((20, 20, 3), dtype=np.uint8)
    writer.write(Event("hand_wash", "info", 1.0, "Hand-wash recorded", 1, "sink"), None)
    writer.write(Event("no_head_covering", "violation", 2.0, "No hairnet or cap", 1, "prep"), frame)
    notifier.close()
    [photo] = fake.calls("sendPhoto")
    body = photo.data.decode(errors="ignore")
    assert "Kitchen" in body and "hairnet or cap" in body
    assert "False alarm" in body and f"fb|{writer._run_id}.1|false_alarm" in body


def test_board_notice_is_sent_as_photo_without_buttons(tmp_path: Path) -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=fake)
    writer = AlertWriter(tmp_path, "Kitchen", echo=False, notifier=notifier)
    notice = Event(
        "board_assigned", "info", 1.0, "Red board is now for raw meat (first use)", None, "board in view"
    )
    writer.write(notice, np.zeros((8, 8, 3), np.uint8))
    notifier.close()
    [photo] = fake.calls("sendPhoto")
    body = photo.data.decode(errors="ignore")
    assert "📌 Red board is now for raw meat" in body and "reply_markup" not in body


def test_caption_says_what_to_do() -> None:
    text = caption(
        "Kitchen", Event("no_gloves", "violation", 3.0, "Preparing food without gloves", 4, "prep")
    )
    assert text.splitlines()[0] == "🚨 Preparing food without gloves"
    assert "Kitchen · prep · person #4" in text and "put on clean gloves" in text


def test_false_alarm_button_is_recorded_and_message_updated(tmp_path: Path) -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=fake)
    writer = AlertWriter(tmp_path, "Kitchen", echo=False, notifier=notifier)
    writer.write(
        Event("bin_full", "violation", 2.0, "Bin is full", None, "bin"), np.zeros((8, 8, 3), np.uint8)
    )
    alert_id = f"{writer._run_id}.1"
    fake.updates = [press(alert_id, "false_alarm"), press(alert_id, "resolved", update_id=6)]
    wait_for(lambda: len(fake.calls("answerCallbackQuery")) == 2)
    notifier.close()

    [answer] = read_feedback(tmp_path).values()
    assert answer["verdict"] == "false_alarm" and answer["by"] == "Manager"
    assert answer["snapshot"] == "snapshots/001_bin_full.jpg"
    [edit] = fake.calls("editMessageCaption")  # the second press is ignored: first answer wins
    fields = json.loads(edit.data)
    assert fields["message_id"] == 77 and "❌ False alarm by Manager" in fields["caption"]
    assert fields["reply_markup"] == {"inline_keyboard": []}
    assert len(fake.calls("answerCallbackQuery")) == 2


def test_presses_after_the_run_are_collected_later(tmp_path: Path) -> None:
    from cleanscan_edge.alerts import record_feedback

    writer = AlertWriter(tmp_path, "Kitchen", echo=False)
    writer.write(Event("no_gloves", "violation", 1.0, "No gloves", 2, "prep"), np.zeros((8, 8, 3), np.uint8))
    alert_id = f"{writer._run_id}.1"
    assert (
        record_feedback(tmp_path, alert_id, "resolved", "Manager")["snapshot"]
        == "snapshots/001_no_gloves.jpg"
    )
    assert record_feedback(tmp_path, alert_id, "false_alarm", "Omar") is None  # first answer counts
    assert record_feedback(tmp_path, "other.1", "resolved", "Manager") is None


def test_presses_from_other_chats_are_ignored(tmp_path: Path) -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=fake)
    writer = AlertWriter(tmp_path, "Kitchen", echo=False, notifier=notifier)
    writer.write(
        Event("bin_full", "violation", 2.0, "Bin is full", None, "bin"), np.zeros((8, 8, 3), np.uint8)
    )
    fake.updates = [press(f"{writer._run_id}.1", "resolved", chat_id=666)]
    wait_for(lambda: not fake.updates and len(fake.calls("getUpdates")) > 1)
    notifier.close()
    assert read_feedback(tmp_path) == {} and not fake.calls("answerCallbackQuery")


def test_report_is_sent_as_html_document() -> None:
    fake = FakeTelegram()
    notifier = TelegramNotifier("T", "1", min_interval_s=0, opener=fake)
    notifier.send_document(b"<html></html>", "report.html", "Hygiene report")
    notifier.close()
    [doc] = fake.calls("sendDocument")
    assert b'name="document"; filename="report.html"' in doc.data and b"Content-Type: text/html" in doc.data
    assert notifier.sent == 1
