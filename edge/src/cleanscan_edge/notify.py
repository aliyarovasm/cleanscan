"""Send alert photos to a manager's Telegram chat and collect their feedback.

Enabled when TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set (in the
environment or a `.env` file). Messages are sent from a background thread so
a slow network never stalls video analysis, and are spaced out to respect
Telegram's limit of about one message per second per chat.

Each alert photo carries "Resolved" and "False alarm" buttons. While CleanScan
runs, a second thread polls for button presses, marks the message and passes
the verdict to whoever registered the alert (AlertWriter writes it to
feedback.jsonl: false alarms are labelled examples for retraining). Presses
made after a run ended wait on Telegram's side (for 24 h) until
`cleanscan-edge feedback` collects them.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path

API = "https://api.telegram.org/bot{token}/{method}"


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal .env reader: KEY=value lines; existing environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


FEEDBACK_PREFIX = "fb"
VERDICTS = {"resolved": "✅ Resolved", "false_alarm": "❌ False alarm"}


def _multipart(
    fields: dict[str, str], file_field: str, filename: str, data: bytes, content_type: str = "image/jpeg"
) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
        )
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n".encode()
    )
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class TelegramNotifier:
    def __init__(
        self,
        token: str,
        chat_id: str,
        min_interval_s: float = 1.1,
        opener: Callable[..., object] = urllib.request.urlopen,
    ) -> None:
        self.token = token
        self.chat_id = chat_id
        self.min_interval_s = min_interval_s
        self._open = opener
        self._queue: queue.Queue[tuple[str, dict, tuple | None] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self.sent = 0
        self.failed = 0
        # Feedback: alert-id prefix -> handler(alert_id, verdict, user name) -> accepted?
        self._handlers: dict[str, Callable[[str, str, str], bool]] = {}
        self._stop = threading.Event()
        self._poller: threading.Thread | None = None
        self._offset = 0

    @classmethod
    def from_env(cls) -> TelegramNotifier | None:
        load_dotenv()
        token, chat_id = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
        return cls(token, chat_id) if token and chat_id else None

    def send_photo(self, jpeg: bytes, caption: str, alert_id: str | None = None) -> None:
        """Send an alert photo; with `alert_id`, add "Resolved" / "False alarm" buttons."""
        fields: dict = {"chat_id": self.chat_id, "caption": caption[:1024]}
        if alert_id is not None:
            buttons = [
                {"text": label, "callback_data": f"{FEEDBACK_PREFIX}|{alert_id}|{verdict}"}
                for verdict, label in VERDICTS.items()
            ]
            fields["reply_markup"] = json.dumps({"inline_keyboard": [buttons]})
        self._queue.put(("sendPhoto", fields, ("photo", "alert.jpg", jpeg)))

    def send_message(self, text: str) -> None:
        self._queue.put(("sendMessage", {"chat_id": self.chat_id, "text": text[:4096]}, None))

    def send_document(
        self, data: bytes, filename: str, caption: str, content_type: str = "text/html"
    ) -> None:
        fields = {"chat_id": self.chat_id, "caption": caption[:1024]}
        self._queue.put(("sendDocument", fields, ("document", filename, data, content_type)))

    def on_feedback(self, prefix: str, handler: Callable[[str, str, str], bool]) -> None:
        """Call `handler(alert_id, verdict, user)` when a button on an alert whose id starts with `prefix`
        is pressed. The handler returns False if the alert already has a verdict."""
        self._handlers[prefix] = handler
        if self._poller is None:
            self._poller = threading.Thread(target=self._poll_feedback, daemon=True)
            self._poller.start()

    def close(self, timeout_s: float = 120.0) -> None:
        """Stop polling for feedback, then wait for queued messages (including answers) to be delivered."""
        self._stop.set()
        if self._poller is not None:
            self._poller.join(10)
        self._queue.put(None)
        self._thread.join(timeout_s)

    def call(self, method: str, fields: dict, file: tuple | None = None, timeout: float = 30) -> dict:
        url = API.format(token=self.token, method=method)
        if file is None:
            body, ctype = json.dumps(fields).encode(), "application/json"
        else:
            field, filename, data, *content_type = file
            body, ctype = _multipart(fields, field, filename, data, *content_type)
        request = urllib.request.Request(url, data=body, headers={"Content-Type": ctype})
        with self._open(request, timeout=timeout) as response:
            return json.loads(response.read())

    def _worker(self) -> None:
        last = 0.0
        while (item := self._queue.get()) is not None:
            method, fields, file = item
            wait = self.min_interval_s - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            try:
                ok = self.call(method, fields, file).get("ok", False)
            except Exception as exc:  # network errors must never stop monitoring
                ok = False
                print(f"  [telegram] {method} failed: {type(exc).__name__}")
            if method in {"sendPhoto", "sendMessage", "sendDocument"}:
                self.sent += ok
                self.failed += not ok
            last = time.monotonic()

    def _poll_feedback(self) -> None:
        while not self._stop.is_set():
            try:
                updates = self.call(
                    "getUpdates",
                    {"offset": self._offset, "timeout": 5, "allowed_updates": ["message", "callback_query"]},
                    timeout=15,
                ).get("result", [])
            except Exception:  # offline: try again shortly
                self._stop.wait(5)
                continue
            for update in updates:
                self._offset = max(self._offset, update["update_id"] + 1)
                if "callback_query" in update:
                    self._handle_press(update["callback_query"])
            self._stop.wait(0.2)

    def _handle_press(self, press: dict) -> None:
        parts = press.get("data", "").split("|")
        message = press.get("message") or {}
        if len(parts) != 3 or parts[0] != FEEDBACK_PREFIX or parts[2] not in VERDICTS:
            return
        if str(message.get("chat", {}).get("id")) != str(self.chat_id):
            return  # only the configured manager chat can give feedback
        _, alert_id, verdict = parts
        user = press.get("from", {}).get("first_name", "someone")
        handler = next((h for prefix, h in self._handlers.items() if alert_id.startswith(prefix)), None)
        if handler is None:
            answer = "This alert is from an earlier run; run `cleanscan-edge feedback` to record it."
        elif not handler(alert_id, verdict, user):
            answer = "This alert already has an answer, or is no longer on record."
        else:
            answer = "Thanks, noted."
        self._queue.put(("answerCallbackQuery", {"callback_query_id": press["id"], "text": answer}, None))
        if answer != "Thanks, noted.":
            return
        note = f"{VERDICTS[verdict]} by {user} at {time.strftime('%H:%M')}"
        self._queue.put(
            (
                "editMessageCaption",
                {
                    "chat_id": self.chat_id,
                    "message_id": message.get("message_id"),
                    "caption": (message.get("caption", "") + "\n\n" + note)[:1024],
                    "reply_markup": {"inline_keyboard": []},
                },
                None,
            )
        )


def recent_chats(token: str, opener: Callable[..., object] = urllib.request.urlopen) -> dict[str, str]:
    """Chats that recently messaged the bot, as {chat_id: name}. Used once during setup."""
    url = API.format(token=token, method="getUpdates") + '?allowed_updates=["message","callback_query"]'
    with opener(url, timeout=30) as response:
        return chats_in(json.loads(response.read()).get("result", []))


def chats_in(updates: list[dict]) -> dict[str, str]:
    """{chat_id: name} for the chats in a getUpdates result."""
    chats = {}
    for update in updates:
        chat = (update.get("message") or update.get("channel_post") or {}).get("chat")
        if chat:
            name = chat.get("title") or " ".join(
                filter(None, [chat.get("first_name"), chat.get("last_name")])
            )
            chats[str(chat["id"])] = name
    return chats
