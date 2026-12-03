"""Rules engine: turns per-frame detections into hygiene events.

Rules are deliberately simple and explainable so a kitchen manager can
understand why an alert fired:

- hand_wash (info): a person's hands stay in a sink zone for >= handwash_min_s.
- no_handwash_before_prep (violation): a person works in a prep zone for
  >= persist_s without a hand-wash since CleanScan first saw them. Only on
  cameras with a sink zone, unless require_handwash_before_prep is true:
  without a sink in view, CleanScan cannot know whether they washed.
- handwash_overdue (violation): a person works in a prep zone more than
  handwash_every_s after their last hand-wash (a kitchen policy; off by default).
  Needs a sink zone in the same way.
- no_head_covering (violation): the head-covering check says "bare" for
  >= persist_s while the person is in a prep zone.
- no_gloves (violation): the glove check says "bare hands" for >= persist_s
  while the person is in a prep zone.
- sink_not_cleared (violation): a sink zone has dishes or food left in it for
  >= sink_clear_max_s.
- bin_full (violation): a bin zone looks full for >= bin_full_persist_s.
- board_assigned (info): a cutting-board colour is seen in use for >= board_persist_s
  for the first time; CleanScan remembers which food it is for (BoardMemory).
- cross_contamination (violation): a board colour is used for >= board_persist_s for
  food it is not for. By default only raw meat, poultry or fish against
  ready-to-eat food counts, the split that matters for food safety.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from cleanscan_edge.config import RuleSettings
from cleanscan_edge.types import Box, Detection, Event
from cleanscan_edge.zones import AUTO_ZONES, ZoneMap

HAND_WASH = "hand_wash"
NO_HANDWASH = "no_handwash_before_prep"
HANDWASH_OVERDUE = "handwash_overdue"
NO_HEAD_COVER = "no_head_covering"
NO_GLOVES = "no_gloves"
SINK_NOT_CLEAR = "sink_not_cleared"
BIN_FULL = "bin_full"
BOARD_ASSIGNED = "board_assigned"
CROSS_CONTAMINATION = "cross_contamination"

MESSAGES = {
    HAND_WASH: "Hand-wash recorded",
    NO_HANDWASH: "Started food prep without washing hands",
    HANDWASH_OVERDUE: "Hand-wash overdue: too long since the last wash",
    NO_HEAD_COVER: "No hairnet or cap while preparing food",
    NO_GLOVES: "Preparing food without gloves",
    SINK_NOT_CLEAR: "Sink not cleared: dishes or food left in the sink",
    BIN_FULL: "Bin is full and needs emptying",
    BOARD_ASSIGNED: "Cutting-board colour learned on first use",
    CROSS_CONTAMINATION: "Cutting board used for the wrong food: cross-contamination risk",
}

# What the manager should do about each violation (shown in Telegram alerts).
ACTIONS = {
    NO_HANDWASH: "Ask them to wash their hands with soap for 20 s before going back to prep.",
    HANDWASH_OVERDUE: "Ask them to wash their hands now, as the kitchen's hand-wash schedule requires.",
    NO_HEAD_COVER: "Ask them to put on a hairnet or cap.",
    NO_GLOVES: "Ask them to put on clean gloves.",
    SINK_NOT_CLEAR: "Ask someone to clear the sink and wash the dishes.",
    BIN_FULL: "Ask someone to empty the bin and fit a new liner.",
    CROSS_CONTAMINATION: "Stop, wash and sanitise this board, and use the board meant for this food.",
    BOARD_ASSIGNED: "From now on, CleanScan alerts if this colour board is used for food it is not meant for.",
}
# Events that are not violations but are sent with a photo, so the manager can check them.
NOTICES = {BOARD_ASSIGNED}

FOOD_NAMES = {
    "raw_meat": "raw meat",
    "raw_poultry": "raw poultry",
    "raw_fish": "raw fish",
    "vegetables": "vegetables and fruit",
    "bread": "bread",
    "cheese": "cheese",
    "cooked": "cooked food",
}
RAW_FOODS = {"raw_meat", "raw_poultry", "raw_fish"}


def food_group(food: str) -> str:
    """Raw animal food or ready-to-eat food: the split that matters for cross-contamination."""
    return "raw" if food in RAW_FOODS else "ready-to-eat"


class BoardMemory:
    """What each cutting-board colour is for: learned on its first use and kept in a JSON file,
    so it survives restarts. The file is plain JSON ({"red": "raw_meat"}) and can be edited."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.assigned: dict[str, str] = {}
        if path is not None and path.exists():
            self.assigned = json.loads(path.read_text())

    def assign(self, colour: str, food: str) -> None:
        self.assigned[colour] = food
        self._save()

    def forget(self) -> None:
        self.assigned.clear()
        self._save()

    def describe(self) -> str:
        return ", ".join(f"{c} = {FOOD_NAMES[f]}" for c, f in self.assigned.items()) or "none yet"

    def _save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.assigned, indent=2) + "\n")


@dataclass(slots=True)
class _PersonState:
    first_seen_s: float
    last_seen_s: float
    sink_since: float | None = None
    wash_counted: bool = False
    washes: int = 0
    last_wash_s: float | None = None
    longest_gap_s: float = 0.0  # longest time without a wash, between washes
    prep_unwashed_since: float | None = None
    overdue_since: float | None = None
    bare_head_since: float | None = None
    bare_hands_since: float | None = None

    def since_wash(self, t: float) -> float:
        """Time since the last hand-wash, or since first seen if they have not washed."""
        return t - (self.last_wash_s if self.last_wash_s is not None else self.first_seen_s)


class RulesEngine:
    def __init__(self, zone_map: ZoneMap, settings: RuleSettings, boards: BoardMemory | None = None) -> None:
        self.zone_map = zone_map
        self.settings = settings
        self.boards = boards or BoardMemory()
        self._update_handwash_rules()
        self.people: dict[int, _PersonState] = {}
        self._zone_bad_since: dict[str, float] = {}
        self._board_since: dict[str, tuple[tuple[str, str], float]] = {}
        self._last_alert: dict[tuple, float] = {}

    def set_zone_map(self, zone_map: ZoneMap) -> None:
        """Switch to new zones (drawn live); zone timers restart, person history is kept."""
        self.zone_map = zone_map
        self._zone_bad_since.clear()
        self._update_handwash_rules()

    def _update_handwash_rules(self) -> None:
        """The hand-wash rules need a sink zone, unless the settings force the first one on or off."""
        self.has_sink = any(z.kind == "sink" for z in self.zone_map.zones)
        forced = self.settings.require_handwash_before_prep
        self.watch_handwash = forced if forced is not None else self.has_sink

    @property
    def hand_washes(self) -> int:
        return sum(p.washes for p in self.people.values())

    def hand_wash_stats(self) -> dict:
        """Hand-wash frequency for the run.

        People are anonymous tracks, so per-person times cover one continuous
        stay in view, not a whole shift; the rate per staff-hour is the
        kitchen-level number to compare across days.
        """
        people = self.people.values()
        staff_s = sum(p.last_seen_s - p.first_seen_s for p in people)
        longest = max((max(p.longest_gap_s, p.since_wash(p.last_seen_s)) for p in people), default=0.0)
        return {
            "washes": self.hand_washes,
            "staff_minutes": round(staff_s / 60, 1),
            # A rate needs enough video to mean anything.
            "per_staff_hour": round(self.hand_washes / (staff_s / 3600), 1) if staff_s >= 600 else None,
            "longest_without_wash_s": round(longest, 1),
        }

    def process(
        self,
        t: float,
        people: list[Detection],
        head_bare: dict[int, bool] | None = None,
        hands_bare: dict[int, bool] | None = None,
        zone_bad: dict[str, bool] | None = None,
        boards: dict[str, tuple[str, str] | None] | None = None,
    ) -> list[Event]:
        """`head_bare` / `hands_bare` map track_id to the latest check (absent = unknown);
        `zone_bad` maps a sink or bin zone name to "needs attention" (absent = not checked);
        `boards` maps a board zone name to the (colour, food) in use, or None."""
        head_bare = head_bare or {}
        hands_bare = hands_bare or {}
        events: list[Event] = []
        s = self.settings

        for det in people:
            tid = det.track_id
            if tid is None:
                continue
            state = self.people.setdefault(tid, _PersonState(first_seen_s=t, last_seen_s=t))
            state.last_seen_s = t
            zones = self.zone_map.zones_for(det.box)
            sink = next((z for z in zones if z.kind == "sink"), None)
            prep = next((z for z in zones if z.kind == "prep"), None)

            # Hand-wash: continuous time with hands in a sink zone.
            if sink is not None:
                if state.sink_since is None:
                    state.sink_since, state.wash_counted = t, False
                if not state.wash_counted and t - state.sink_since >= s.handwash_min_s:
                    state.longest_gap_s = max(state.longest_gap_s, state.since_wash(state.sink_since))
                    state.wash_counted = True
                    state.washes += 1
                    state.last_wash_s = t
                    state.prep_unwashed_since = None
                    events.append(self._event(HAND_WASH, "info", t, det.box, sink.name, tid))
            else:
                state.sink_since = None

            # Food prep without a recorded hand-wash.
            if prep is not None and self.watch_handwash and state.washes == 0:
                if state.prep_unwashed_since is None:
                    state.prep_unwashed_since = t
                if t - state.prep_unwashed_since >= s.persist_s:
                    events.extend(self._alert(NO_HANDWASH, t, det.box, prep.name, tid))
            elif prep is None:
                state.prep_unwashed_since = None

            # Hand-wash frequency: still preparing food too long after the last wash.
            # People who never washed are covered by the rule above, unless it is off.
            every = s.handwash_every_s
            sink_known = self.watch_handwash or self.has_sink
            due = every is not None and sink_known and (state.washes > 0 or not self.watch_handwash)
            if prep is not None and due and state.since_wash(t) > every:
                if state.overdue_since is None:
                    state.overdue_since = t
                if t - state.overdue_since >= s.persist_s:
                    events.extend(self._alert(HANDWASH_OVERDUE, t, det.box, prep.name, tid))
            else:
                state.overdue_since = None

            # Head covering and gloves while preparing food.
            bare = head_bare.get(tid)
            if prep is not None and s.check_head_covering and bare is True:
                if state.bare_head_since is None:
                    state.bare_head_since = t
                if t - state.bare_head_since >= s.persist_s:
                    events.extend(self._alert(NO_HEAD_COVER, t, det.box, prep.name, tid))
            elif bare is False or prep is None:
                state.bare_head_since = None

            bare = hands_bare.get(tid)
            if prep is not None and s.check_gloves and bare is True:
                if state.bare_hands_since is None:
                    state.bare_hands_since = t
                if t - state.bare_hands_since >= s.persist_s:
                    events.extend(self._alert(NO_GLOVES, t, det.box, prep.name, tid))
            elif bare is False or prep is None:
                state.bare_hands_since = None

        events.extend(self._zone_rules(t, zone_bad or {}))
        if s.check_boards:
            events.extend(self._board_rules(t, boards or {}))
        return events

    def _board_rules(self, t: float, readings: dict[str, tuple[str, str] | None]) -> list[Event]:
        """Learn each board colour's food on first use; flag a later use for food it is not for."""
        s = self.settings
        events = []
        for zone, reading in readings.items():
            if reading is None:
                self._board_since.pop(zone, None)
                continue
            since = self._board_since.get(zone)
            if since is None or since[0] != reading:
                since = self._board_since[zone] = (reading, t)
            if t - since[1] < s.board_persist_s:
                continue
            colour, food = reading
            assigned = self.boards.assigned.get(colour)
            rect = self._zone_rect(zone)
            if assigned is None:
                self.boards.assign(colour, food)
                message = f"{colour.capitalize()} board is now for {FOOD_NAMES[food]} (first use)"
                events.append(Event(BOARD_ASSIGNED, "info", t, message, None, zone, rect))
            elif assigned != food and (s.board_exact_food or food_group(assigned) != food_group(food)):
                message = (
                    f"{colour.capitalize()} board is for {FOOD_NAMES[assigned]} "
                    f"but is being used for {FOOD_NAMES[food]}"
                )
                events.extend(self._alert(CROSS_CONTAMINATION, t, rect, zone, None, message, key=colour))
        return events

    def _zone_rect(self, name: str) -> Box:
        zm = self.zone_map
        zone = next((z for z in zm.zones if z.name == name), None)
        return zm.rect(zone) if zone is not None else (0, 0, zm.width, zm.height)

    def _zone_rules(self, t: float, zone_bad: dict[str, bool]) -> list[Event]:
        s = self.settings
        rules = {
            "sink": (s.check_sink_clear, s.sink_clear_max_s, SINK_NOT_CLEAR),
            "bin": (s.check_bin_full, s.bin_full_persist_s, BIN_FULL),
        }
        zm = self.zone_map
        # Drawn zones, plus the whole picture for kinds checked in auto mode.
        targets = [(z.name, z.kind, zm.rect(z)) for z in zm.zones]
        targets += [(name, kind, (0, 0, zm.width, zm.height)) for kind, name in AUTO_ZONES.items()]
        events = []
        for name, zone_kind, rect in targets:
            enabled, persist, kind = rules.get(zone_kind, (False, 0.0, ""))
            if not enabled or name not in zone_bad:
                continue  # unknown (not checked yet, hidden by people, out of view): keep the timer
            if not zone_bad[name]:
                self._zone_bad_since.pop(name, None)
                continue
            since = self._zone_bad_since.setdefault(name, t)
            if t - since >= persist:
                events.extend(self._alert(kind, t, rect, name, None))
        return events

    def _alert(
        self,
        kind: str,
        t: float,
        box: Box,
        zone: str,
        track_id: int | None,
        message: str | None = None,
        key: str | None = None,
    ) -> list[Event]:
        # Person alerts cool down per person; zone alerts (track_id None) per zone, or per `key`.
        cooldown_key = (kind, track_id if track_id is not None else zone, key)
        last = self._last_alert.get(cooldown_key)
        if last is not None and t - last < self.settings.cooldown_s:
            return []
        self._last_alert[cooldown_key] = t
        return [self._event(kind, "violation", t, box, zone, track_id, message)]

    @staticmethod
    def _event(
        kind: str,
        severity: str,
        t: float,
        box: Box,
        zone: str,
        track_id: int | None,
        message: str | None = None,
    ) -> Event:
        return Event(
            type=kind,
            severity=severity,
            timestamp_s=t,
            message=message or MESSAGES[kind],
            track_id=track_id,
            zone=zone,
            box=box,
        )
