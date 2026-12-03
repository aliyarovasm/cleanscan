"""Run detection, tracking and hygiene rules over one camera and write the results.

Outputs in `out_dir`:
    events.jsonl    every event (hand-washes, board notices and violations)
    snapshots/      one photo per violation or board notice, zones and people drawn, faces pixelated
    summary.json    totals used by the report
    board_colours.json  what each cutting-board colour is for (kept across runs)
    annotated.mp4   only with `save_video`: every analysed frame drawn the same way
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from cleanscan_edge.alerts import AlertWriter
from cleanscan_edge.annotate import FindPoses, render
from cleanscan_edge.config import CameraConfig
from cleanscan_edge.detectors import Detector
from cleanscan_edge.ingest import FrameSource
from cleanscan_edge.notify import TelegramNotifier
from cleanscan_edge.rules import FOOD_NAMES, MESSAGES, NOTICES, BoardMemory, RulesEngine
from cleanscan_edge.tracking import IoUTracker
from cleanscan_edge.types import Detection, Event
from cleanscan_edge.zones import AUTO_ZONES, Zone, ZoneMap

BANNER_S = 3.0  # how long an alert banner stays on screen


# Live state shown on each zone label: (looks fine, needs attention).
ZONE_STATE = {"sink": ("clear", "not cleared"), "bin": ("ok", "full")}


class PersonChecker(Protocol):
    def update(self, image: np.ndarray, people: list[Detection]) -> dict[int, bool]: ...


class BoardReading(Protocol):
    colour: str
    food: str | None


class BoardChecker(Protocol):
    def update(
        self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection]
    ) -> dict[str, BoardReading | None]: ...


class ZoneChecker(Protocol):
    last_p: dict[str, float]

    def update(
        self, image: np.ndarray, zone_map: ZoneMap, people: list[Detection], kinds: set[str]
    ) -> dict[str, bool]: ...


@dataclass(slots=True)
class Checks:
    """Optional model-based checks; each one runs only if the camera config enables it."""

    head: PersonChecker | None = None
    gloves: PersonChecker | None = None
    zones: ZoneChecker | None = None
    boards: BoardChecker | None = None
    poses: FindPoses | None = None  # keeps the face blur on close-ups to the head


@dataclass(slots=True)
class RunStats:
    frames: int = 0
    detections: int = 0
    seconds: float = 0.0
    duration_s: float = 0.0
    people: int = 0
    hand_washes: int = 0
    per_label: dict[str, int] = field(default_factory=dict)
    alerts: dict[str, int] = field(default_factory=dict)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0


def run(
    source: FrameSource,
    detector: Detector,
    out_dir: Path | None = None,
    config: CameraConfig | None = None,
    checks: Checks | None = None,
    notifier: TelegramNotifier | None = None,
    on_frame: Callable[[np.ndarray, str, list[Event]], None] | None = None,
    zone_updates: Callable[[], list[Zone] | None] | None = None,
    board_memory: BoardMemory | None = None,
    save_video: bool = False,
) -> RunStats:
    """`on_frame(annotated_image, status_line, events)` is called after every frame (live view).
    `zone_updates()` may return a new zone list (zones drawn in the live page), else None.
    `board_memory` defaults to out_dir/board_colours.json, so boards are remembered across runs.
    `save_video` also writes annotated.mp4, for checking a recorded clip; a kitchen camera keeps
    only the alert photos."""
    config = config or CameraConfig(name=Path(source.uri).stem)
    checks = checks or Checks()
    rules = config.rules
    zone_kinds = {k for k, on in (("sink", rules.check_sink_clear), ("bin", rules.check_bin_full)) if on}
    if board_memory is None and rules.check_boards:
        board_memory = BoardMemory(out_dir / "board_colours.json" if out_dir is not None else None)
    stats = RunStats()
    tracker = IoUTracker()
    alerts = AlertWriter(out_dir, config.name, notifier=notifier) if out_dir is not None else None
    video_path = out_dir / "annotated.mp4" if save_video and out_dir is not None else None
    writer: cv2.VideoWriter | None = None
    engine: RulesEngine | None = None
    zone_map: ZoneMap | None = None
    banners: list[tuple[float, str]] = []
    active: dict[int | str, float] = {}  # track_id or zone name -> time of last violation
    started = time.perf_counter()

    try:
        for frame in source:
            t = frame.timestamp_s
            if engine is None:
                height, width = frame.image.shape[:2]
                zone_map = ZoneMap(config.zones, width, height)
                engine = RulesEngine(zone_map, config.rules, board_memory)
            if zone_updates is not None and (new_zones := zone_updates()) is not None:
                zone_map = ZoneMap(new_zones, zone_map.width, zone_map.height)
                engine.set_zone_map(zone_map)
                if checks.zones is not None:
                    checks.zones.reset()

            detections = detector.predict(frame.image)
            people = tracker.update([d for d in detections if d.label == "person"])
            head_bare = (
                checks.head.update(frame.image, people) if checks.head and rules.check_head_covering else {}
            )
            hands_bare = (
                checks.gloves.update(frame.image, people) if checks.gloves and rules.check_gloves else {}
            )
            zone_bad = (
                checks.zones.update(frame.image, zone_map, people, zone_kinds)
                if checks.zones and zone_kinds
                else {}
            )
            readings = (
                checks.boards.update(frame.image, zone_map, people)
                if checks.boards and rules.check_boards
                else {}
            )
            boards = {name: (r.colour, r.food) if r else None for name, r in readings.items()}
            events = engine.process(t, people, head_bare, hands_bare, zone_bad, boards)

            stats.frames += 1
            stats.duration_s = t
            stats.detections += len(detections)
            for d in detections:
                stats.per_label[d.label] = stats.per_label.get(d.label, 0) + 1

            states = _zone_states(zone_map, zone_kinds, zone_bad, checks)
            if rules.check_boards:
                states += _board_states(zone_map, boards, engine.boards)
            states += "".join(
                f", #{d.track_id}: {_person_state(engine, d.track_id, t, head_bare, hands_bare)}"
                for d in people
                if d.track_id in engine.people
            )
            status = f"{t:.0f}s, {len(people)} people in view{states}"
            if source.is_live and stats.frames % 25 == 1:
                print(f"  watching: {status} (Ctrl+C to stop)", flush=True)

            for e in events:
                prefix = "ALERT" if e.severity == "violation" else "OK"
                who = f"#{e.track_id}" if e.track_id is not None else e.zone
                banners.append((t, f"{prefix} {who}: {e.message}"))
                if e.severity == "violation":
                    active[e.track_id if e.track_id is not None else e.zone] = t
                    stats.alerts[e.type] = stats.alerts.get(e.type, 0) + 1
            banners = [(bt, text) for bt, text in banners if t - bt <= BANNER_S][-3:]
            recent = {key for key, vt in active.items() if t - vt <= BANNER_S}
            tags = _tags(engine, t, head_bare, hands_bare)
            zone_tags = {name: ZONE_STATE[zone_map.kind_of(name)][bad] for name, bad in zone_bad.items()}
            zone_tags |= {name: f"{c} board, {FOOD_NAMES[f]}" for name, (c, f) in _in_use(boards).items()}

            # A frame is drawn only for the live view, alert photos and a saved video.
            photo = alerts is not None and any(e.severity == "violation" or e.type in NOTICES for e in events)
            image = None
            if on_frame is not None or video_path is not None or photo:
                image = render(
                    frame.image,
                    people,
                    zone_map,
                    violators={k for k in recent if isinstance(k, int)},
                    tags=tags,
                    alert_zones={k for k in recent if isinstance(k, str)},
                    zone_tags=zone_tags,
                    banners=[text for _, text in banners],
                    blur_faces=config.blur_faces,
                    extra_blur=[d.box for d in detections if d.label == "person"],
                    find_poses=checks.poses,
                )
            if on_frame is not None:
                on_frame(image, status, events)
            if alerts is not None:
                for e in events:
                    alerts.write(e, image)
            if video_path is not None:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(
                        str(video_path), fourcc, source.effective_fps, image.shape[1::-1]
                    )
                writer.write(image)
    except KeyboardInterrupt:  # stopping a live camera with Ctrl+C still saves results
        print("\n  stopped by user")
    finally:
        if writer is not None:
            writer.release()

    stats.seconds = time.perf_counter() - started
    if engine is not None:
        stats.people = len(engine.people)
        stats.hand_washes = engine.hand_washes
    if out_dir is not None:
        _write_summary(out_dir, config, source, stats, zone_map, engine)
    return stats


def _in_use(boards: dict[str, tuple[str, str | None] | None]) -> dict[str, tuple[str, str]]:
    return {name: r for name, r in boards.items() if r is not None and r[1] is not None}


def _board_states(zone_map: ZoneMap, boards: dict, memory: BoardMemory) -> str:
    """Board in use and the learned colours, for the status line."""
    drawn = [z.name for z in zone_map.zones if z.kind == "board"]
    in_use = _in_use(boards)
    parts = []
    for name in drawn or [AUTO_ZONES["board"]]:
        if name in in_use:
            colour, food = in_use[name]
            parts.append(f"{name}: {colour} board, {FOOD_NAMES[food]}")
        elif drawn:
            parts.append(f"{name}: not in use")
    if not drawn and not in_use:
        parts.append("no board in use")
    parts.append(f"boards learned: {memory.describe()}")
    return "".join(f", {p}" for p in parts)


def _ago(seconds: float) -> str:
    return f"{seconds:.0f} s ago" if seconds < 60 else f"{seconds / 60:.0f} min ago"


def _zone_states(zone_map: ZoneMap, kinds: set[str], zone_bad: dict[str, bool], checks: Checks) -> str:
    """Live state of every checked sink and bin, for the status line."""
    if checks.zones is None:
        return ""
    parts = []
    for kind in sorted(kinds):
        drawn = [z.name for z in zone_map.zones if z.kind == kind]
        for name in drawn or [AUTO_ZONES[kind]]:
            if name in zone_bad:
                score = checks.zones.last_p.get(name, 0.0)
                parts.append(f"{name}: {ZONE_STATE[kind][zone_bad[name]]} (score {score:.2f})")
            elif drawn:
                parts.append(f"{name}: not checked yet (step out of view)")
            else:
                parts.append(f"no {kind} in view")
    return "".join(f", {p}" for p in parts)


def _person_state(
    engine: RulesEngine, tid: int, t: float, head_bare: dict[int, bool], hands_bare: dict[int, bool]
) -> str:
    person = engine.people[tid]
    if person.washes:
        parts = [f"washed {person.washes}x, last {_ago(person.since_wash(t))}"]
    else:
        parts = [f"no hand-wash in {person.since_wash(t):.0f} s"]
    if tid in head_bare:
        parts.append("head bare" if head_bare[tid] else "head covered")
    if tid in hands_bare:
        parts.append("no gloves" if hands_bare[tid] else "hands ok")
    return ", ".join(parts)


def _tags(
    engine: RulesEngine, t: float, head_bare: dict[int, bool], hands_bare: dict[int, bool]
) -> dict[int, str]:
    tags = {}
    for tid, person in engine.people.items():
        parts = []
        if person.washes:
            parts.append(f"washed x{person.washes}, {_ago(person.since_wash(t))}")
        if head_bare.get(tid):
            parts.append("no head cover")
        if hands_bare.get(tid):
            parts.append("no gloves")
        if parts:
            tags[tid] = ", ".join(parts)
    return tags


def _write_summary(
    out_dir: Path,
    config: CameraConfig,
    source: FrameSource,
    stats: RunStats,
    zone_map: ZoneMap | None,
    engine: RulesEngine | None,
) -> None:
    every = config.rules.handwash_every_s
    summary = {
        "camera": config.name,
        "source": Path(source.uri).name,
        "duration_s": round(stats.duration_s, 1),
        "frames_analysed": stats.frames,
        "fps": round(stats.fps, 1),
        "people_seen": stats.people,
        "hand_washes": stats.hand_washes,
        "hand_wash": engine.hand_wash_stats() if engine else None,
        "boards": dict(engine.boards.assigned) if engine and config.rules.check_boards else None,
        "alerts": stats.alerts,
        "alert_labels": {k: MESSAGES[k] for k in stats.alerts},
        "zones": [z.name for z in (zone_map.zones if zone_map else config.zones)],
        "checks": [
            name
            for name, on in (
                ("hand-wash before prep", engine.watch_handwash if engine else False),
                (f"hand-wash every {every / 60:g} min" if every else "", bool(every)),
                ("head covering", config.rules.check_head_covering),
                ("gloves", config.rules.check_gloves),
                ("sink cleared", config.rules.check_sink_clear),
                ("bin fullness", config.rules.check_bin_full),
                ("cutting boards", config.rules.check_boards),
            )
            if on
        ],
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
