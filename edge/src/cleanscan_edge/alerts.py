"""Write events to disk: a JSON-lines log plus a photo snapshot for every violation.

With a Telegram notifier, each violation photo is also sent to the manager
with "Resolved" / "False alarm" buttons; their answers go to feedback.jsonl
next to the snapshots, so false alarms become labelled examples.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from cleanscan_edge.notify import TelegramNotifier
from cleanscan_edge.rules import ACTIONS, NOTICES
from cleanscan_edge.types import Event


def caption(camera: str, event: Event) -> str:
    who = f"person #{event.track_id}" if event.track_id is not None else None
    where = " · ".join(filter(None, [camera, event.zone, who]))
    lines = [
        f"{'🚨' if event.severity == 'violation' else '📌'} {event.message}",
        f"📷 {where}",
        f"🕒 {time.strftime('%H:%M:%S')} (video time {event.timestamp_s:.1f} s)",
    ]
    if event.type in ACTIONS:
        lines.append(f"👉 {ACTIONS[event.type]}")
    return "\n".join(lines)


class AlertWriter:
    def __init__(
        self, out_dir: Path, camera: str, echo: bool = True, notifier: TelegramNotifier | None = None
    ) -> None:
        self.out_dir = out_dir
        self.camera = camera
        self.echo = echo
        self.notifier = notifier
        self.snapshots = out_dir / "snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self.log_path = out_dir / "events.jsonl"
        self.log_path.write_text("")
        self.feedback_path = out_dir / "feedback.jsonl"
        self.feedback_path.unlink(missing_ok=True)
        self.count = 0
        # Alert ids are unique per run, so buttons on old alerts never update new ones.
        self._run_id = uuid.uuid4().hex[:8]
        self._lock = threading.Lock()
        if notifier is not None:
            notifier.on_feedback(self._run_id, self._on_feedback)

    def write(self, event: Event, frame: np.ndarray | None = None) -> None:
        record = asdict(event) | {"camera": self.camera}
        jpeg = None
        if frame is not None and (event.severity == "violation" or event.type in NOTICES):
            self.count += 1
            name = f"{self.count:03d}_{event.type}.jpg"
            ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            jpeg = encoded.tobytes() if ok else None
            (self.snapshots / name).write_bytes(encoded.tobytes())
            record["snapshot"] = f"snapshots/{name}"
            if event.severity == "violation":  # violations get feedback buttons
                record["alert_id"] = f"{self._run_id}.{self.count}"
        with self._lock, self.log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if self.notifier is not None and jpeg is not None:
            self.notifier.send_photo(jpeg, caption(self.camera, event), record.get("alert_id"))
        if self.echo:
            icon = "ALERT" if event.severity == "violation" else "info "
            who = f"person #{event.track_id}" if event.track_id is not None else ""
            print(
                f"  [{icon}] {self.camera} t={event.timestamp_s:5.1f}s {who:11} {event.message} ({event.zone})"
            )

    def _on_feedback(self, alert_id: str, verdict: str, user: str) -> bool:
        with self._lock:
            saved = record_feedback(self.out_dir, alert_id, verdict, user)
        if saved and self.echo:
            print(f"  [telegram] {user}: {saved['snapshot']} is {verdict.replace('_', ' ')}")
        return saved is not None


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def record_feedback(out_dir: Path, alert_id: str, verdict: str, user: str) -> dict | None:
    """Save a manager's answer to an alert in out_dir/feedback.jsonl.

    Returns the saved record, or None if the alert is not in this folder or
    already has an answer (the first answer counts).
    """
    alert = next((e for e in read_events(out_dir / "events.jsonl") if e.get("alert_id") == alert_id), None)
    feedback_path = out_dir / "feedback.jsonl"
    if alert is None or any(r["alert_id"] == alert_id for r in read_events(feedback_path)):
        return None
    record = {k: alert[k] for k in ("alert_id", "camera", "type", "timestamp_s", "snapshot")}
    record |= {"verdict": verdict, "by": user, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with feedback_path.open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record


def read_feedback(out_dir: Path) -> dict[str, dict]:
    """Manager answers for one camera folder, by snapshot path."""
    return {r["snapshot"]: r for r in read_events(out_dir / "feedback.jsonl")}
