"""Per-camera configuration loaded from YAML (see configs/ in the repo root)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cleanscan_edge.zones import Zone


@dataclass(frozen=True, slots=True)
class RuleSettings:
    # A sink visit at least this long counts as a hand-wash (FDA Food Code: at least 20 s).
    handwash_min_s: float = 20.0
    # A person's violation must last this long before it becomes an alert. Five minutes let someone
    # who has just come in reach the sink or put on a hairnet before CleanScan flags them.
    persist_s: float = 300.0
    # Do not repeat the same alert for the same person within this window.
    cooldown_s: float = 600.0
    # Alert when someone prepares food with no hand-wash recorded. None (the default) means "only on
    # cameras that see a sink zone": without one, CleanScan cannot tell whether anyone washed.
    require_handwash_before_prep: bool | None = None
    # Kitchen policy, e.g. 1800 = wash at least every 30 min while preparing food (None = off).
    # Like the rule above, it needs a sink zone unless require_handwash_before_prep is true.
    handwash_every_s: float | None = None
    check_head_covering: bool = False
    # Gloves are required only for some tasks (e.g. ready-to-eat food), so this is per camera.
    check_gloves: bool = False
    check_sink_clear: bool = False
    # Dishes or food may sit in a sink this long before it counts as "not cleared".
    sink_clear_max_s: float = 300.0
    check_bin_full: bool = False
    # A bin must look full this long before an alert (no alert while it is being emptied).
    bin_full_persist_s: float = 300.0
    # Cutting boards: learn each colour's food on first use, alert on cross-contamination.
    check_boards: bool = False
    # A board must show the same colour and food this long before it is learned or alerts.
    board_persist_s: float = 10.0
    # False: alert only when raw meat, poultry or fish meet ready-to-eat food (the food-safety
    # risk). True: alert on any change of food, e.g. a raw-meat board used for raw fish.
    board_exact_food: bool = False


# With no prep zone marked, the whole picture counts as food prep. The 5-minute timers keep
# people who only pass through from being flagged.
WHOLE_VIEW = Zone("whole view", "prep", ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)))


def with_default_prep(zones: list[Zone]) -> list[Zone]:
    """The zones, plus the whole picture as the prep zone when none is marked."""
    return zones if any(z.kind == "prep" for z in zones) else [*zones, WHOLE_VIEW]


@dataclass(frozen=True, slots=True)
class CameraConfig:
    name: str
    zones: list[Zone] = field(default_factory=list)
    rules: RuleSettings = field(default_factory=RuleSettings)
    blur_faces: bool = True
    # Where the video comes from (rtsp:// URL, file or webcam index); `run --source` overrides it.
    source: str | None = None


def load_config(path: Path) -> CameraConfig:
    raw = yaml.safe_load(path.read_text()) or {}
    zones = [
        Zone(name=z["name"], kind=z["kind"], polygon=tuple(tuple(p) for p in z["polygon"]))
        for z in raw.get("zones", [])
    ]
    return CameraConfig(
        name=raw.get("camera", path.stem),
        zones=with_default_prep(zones),
        rules=RuleSettings(**raw.get("rules", {})),
        blur_faces=raw.get("blur_faces", True),
        source=raw.get("source"),
    )
