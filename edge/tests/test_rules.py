from pathlib import Path

import pytest

from cleanscan_edge.config import WHOLE_VIEW, RuleSettings, load_config
from cleanscan_edge.rules import (
    BIN_FULL,
    BOARD_ASSIGNED,
    CROSS_CONTAMINATION,
    HAND_WASH,
    HANDWASH_OVERDUE,
    NO_GLOVES,
    NO_HANDWASH,
    NO_HEAD_COVER,
    SINK_NOT_CLEAR,
    BoardMemory,
    RulesEngine,
)
from cleanscan_edge.types import Detection
from cleanscan_edge.zones import Zone, ZoneMap

# 100x100 frame: sink on the left half, prep counter on the right half.
SINK = Zone("sink", "sink", ((0, 0), (0.5, 0), (0.5, 1), (0, 1)))
PREP = Zone("counter", "prep", ((0.5, 0), (1, 0), (1, 1), (0.5, 1)))
AT_SINK = Detection("person", 0.9, (10, 0, 40, 100), track_id=1)
AT_PREP = Detection("person", 0.9, (60, 0, 90, 100), track_id=1)


def engine(**settings) -> RulesEngine:
    defaults = dict(handwash_min_s=5, persist_s=2, board_persist_s=2, cooldown_s=60)
    return RulesEngine(ZoneMap([SINK, PREP], 100, 100), RuleSettings(**(defaults | settings)))


def run(eng: RulesEngine, steps: list[tuple[float, Detection]], **kw) -> list[str]:
    return [e.type for t, det in steps for e in eng.process(t, [det], **kw)]


def test_zone_overlap_uses_hands_band() -> None:
    zm = ZoneMap([SINK, PREP], 100, 100)
    assert zm.overlap(SINK, AT_SINK.box) == pytest.approx(1.0)
    assert zm.overlap(PREP, AT_SINK.box) == 0.0
    assert [z.name for z in zm.zones_for((40, 0, 60, 100))] == ["sink", "counter"]


def test_handwash_counted_after_min_time() -> None:
    eng = engine()
    events = run(eng, [(t, AT_SINK) for t in range(0, 7)])
    assert events == [HAND_WASH]
    assert eng.hand_washes == 1


def test_short_sink_visit_is_not_a_wash() -> None:
    eng = engine()
    assert run(eng, [(0, AT_SINK), (2, AT_SINK), (3, AT_PREP)]) == []
    assert eng.hand_washes == 0


def test_prep_without_wash_alerts_once_within_cooldown() -> None:
    events = run(engine(), [(t, AT_PREP) for t in range(0, 30)])
    assert events == [NO_HANDWASH]


def test_prep_without_wash_needs_persistence() -> None:
    assert run(engine(), [(0, AT_PREP), (1, AT_PREP)]) == []


def test_no_alert_when_person_washed_first() -> None:
    steps = [(t, AT_SINK) for t in range(0, 6)] + [(t, AT_PREP) for t in range(6, 20)]
    assert run(engine(), steps) == [HAND_WASH]


def wash_then_prep(wash_at: float, prep_from: float, prep_to: float) -> list[tuple[float, Detection]]:
    return [(t, AT_SINK) for t in range(int(wash_at), int(wash_at) + 6)] + [
        (t, AT_PREP) for t in range(int(prep_from), int(prep_to))
    ]


def test_handwash_overdue_after_policy_interval() -> None:
    # Washed at t=5; the policy is every 20 s, so overdue from t=26, alert after 2 s more.
    eng = engine(handwash_every_s=20)
    events = [(e.type, e.timestamp_s) for t, d in wash_then_prep(0, 6, 36) for e in eng.process(t, [d])]
    assert events == [(HAND_WASH, 5), (HANDWASH_OVERDUE, 28)]


def test_washing_again_resets_the_clock_and_stats_track_frequency() -> None:
    eng = engine(handwash_every_s=20)
    steps = wash_then_prep(0, 6, 21) + wash_then_prep(21, 27, 46)  # washes at t=5 and t=26
    assert run(eng, steps) == [HAND_WASH, HAND_WASH]
    stats = eng.hand_wash_stats()
    assert stats["washes"] == 2
    assert stats["longest_without_wash_s"] == 19  # t=26 to last seen at t=45
    assert stats["per_staff_hour"] is None  # under 10 min of staff time: no rate


def test_handwash_frequency_is_off_by_default() -> None:
    assert run(engine(), wash_then_prep(0, 6, 200)) == [HAND_WASH]


def test_alert_repeats_after_cooldown() -> None:
    events = run(engine(cooldown_s=10), [(t, AT_PREP) for t in range(0, 25)])
    assert events == [NO_HANDWASH] * 3  # t=2, 12, 22


def test_head_covering_alert_only_when_enabled_and_bare() -> None:
    steps = [(t, AT_PREP) for t in range(0, 5)]
    kw = dict(require_handwash_before_prep=False)
    assert run(engine(**kw), steps, head_bare={1: True}) == []
    assert run(engine(check_head_covering=True, **kw), steps, head_bare={1: True}) == [NO_HEAD_COVER]
    assert run(engine(check_head_covering=True, **kw), steps, head_bare={1: False}) == []


def test_glove_alert_only_when_enabled_and_bare() -> None:
    steps = [(t, AT_PREP) for t in range(0, 5)]
    kw = dict(require_handwash_before_prep=False)
    assert run(engine(**kw), steps, hands_bare={1: True}) == []
    assert run(engine(check_gloves=True, **kw), steps, hands_bare={1: True}) == [NO_GLOVES]
    assert run(engine(check_gloves=True, **kw), steps, hands_bare={1: False}) == []


BIN = Zone("kitchen bin", "bin", ((0.8, 0.8), (1, 0.8), (1, 1), (0.8, 1)))


def zone_engine(**settings) -> RulesEngine:
    defaults = dict(check_sink_clear=True, check_bin_full=True, sink_clear_max_s=10, bin_full_persist_s=3)
    return RulesEngine(ZoneMap([SINK, BIN], 100, 100), RuleSettings(**(defaults | settings)))


def zone_run(eng: RulesEngine, states: list[tuple[float, dict[str, bool]]]) -> list[tuple[str, str]]:
    return [(e.type, e.zone) for t, bad in states for e in eng.process(t, [], zone_bad=bad)]


def test_sink_alert_after_dishes_stay_too_long() -> None:
    eng = zone_engine()
    assert zone_run(eng, [(t, {"sink": True}) for t in range(0, 9)]) == []
    assert zone_run(eng, [(10, {"sink": True})]) == [(SINK_NOT_CLEAR, "sink")]


def test_sink_timer_resets_when_cleared_but_not_when_hidden() -> None:
    eng = zone_engine()
    # Cleared at t=5: the timer restarts, so no alert by t=12.
    states = [(t, {"sink": t != 5}) for t in range(0, 13)]
    assert zone_run(eng, states) == []
    # Hidden by a person (zone missing from the map) keeps the timer running.
    eng = zone_engine()
    states = [(t, {} if 3 <= t <= 8 else {"sink": True}) for t in range(0, 11)]
    assert zone_run(eng, states) == [(SINK_NOT_CLEAR, "sink")]


def test_bin_full_alert_has_zone_box_and_cools_down() -> None:
    eng = zone_engine(cooldown_s=60)
    events = [e for t in range(0, 20) for e in eng.process(t, [], zone_bad={"kitchen bin": True})]
    assert [(e.type, e.track_id) for e in events] == [(BIN_FULL, None)]
    assert events[0].box == (80, 80, 100, 100)


def test_auto_sink_and_bin_without_zones() -> None:
    # No sink or bin zone: the checks report on the whole picture as "sink in view" / "bin in view".
    eng = RulesEngine(
        ZoneMap([], 100, 100),
        RuleSettings(check_sink_clear=True, sink_clear_max_s=2, check_bin_full=True, bin_full_persist_s=2),
    )
    states = [(t, {"sink in view": True}) for t in range(0, 3)] + [
        (t, {"bin in view": True}) for t in range(3, 6)
    ]
    events = [e for t, bad in states for e in eng.process(t, [], zone_bad=bad)]
    assert [(e.type, e.zone, e.box) for e in events] == [
        (SINK_NOT_CLEAR, "sink in view", (0, 0, 100, 100)),
        (BIN_FULL, "bin in view", (0, 0, 100, 100)),
    ]


def test_zone_checks_off_by_default() -> None:
    eng = RulesEngine(ZoneMap([SINK, BIN], 100, 100), RuleSettings())
    assert zone_run(eng, [(t, {"sink": True, "kitchen bin": True}) for t in range(0, 1000, 50)]) == []


def test_load_config(tmp_path: Path) -> None:
    path = tmp_path / "cam.yaml"
    path.write_text(
        "camera: Kitchen 1\n"
        "zones:\n"
        "  - {name: counter, kind: prep, polygon: [[0.5, 0], [1, 0], [1, 1]]}\n"
        "rules: {persist_s: 1.5}\n"
    )
    cfg = load_config(path)
    assert cfg.name == "Kitchen 1"
    assert cfg.zones[0].kind == "prep"
    assert cfg.rules.persist_s == 1.5
    assert cfg.rules.handwash_min_s == 20.0


def test_rejects_unknown_zone_kind() -> None:
    with pytest.raises(ValueError):
        Zone("x", "toilet", ((0, 0), (1, 0), (1, 1)))
    assert Zone("x", "bin", ((0, 0), (1, 0), (1, 1))).kind == "bin"


def board_run(eng: RulesEngine, steps: list[tuple[float, tuple[str, str] | None]]) -> list:
    return [(e.type, e.message) for t, r in steps for e in eng.process(t, [], boards={"board in view": r})]


def test_board_colour_is_learned_on_first_use_then_misuse_alerts() -> None:
    eng = engine(check_boards=True)
    meat = [(t, ("red", "raw_meat")) for t in range(0, 4)]
    veg = [(t, ("red", "vegetables")) for t in range(10, 14)]
    events = board_run(eng, meat + veg)
    assert events == [
        (BOARD_ASSIGNED, "Red board is now for raw meat (first use)"),
        (CROSS_CONTAMINATION, "Red board is for raw meat but is being used for vegetables and fruit"),
    ]
    assert eng.boards.assigned == {"red": "raw_meat"}


def test_other_colours_are_learned_separately_and_correct_use_is_fine() -> None:
    eng = engine(check_boards=True)
    steps = [(t, ("red", "raw_meat")) for t in range(0, 3)] + [
        (t, ("green", "vegetables")) for t in range(3, 6)
    ]
    steps += [(t, ("red", "raw_meat")) for t in range(6, 20)] + [
        (t, ("green", "bread")) for t in range(20, 30)
    ]
    assert [e for e, _ in board_run(eng, steps)] == [BOARD_ASSIGNED, BOARD_ASSIGNED]


def test_raw_foods_share_a_group_unless_exact_food_is_required() -> None:
    steps = [(t, ("red", "raw_meat")) for t in range(0, 3)] + [
        (t, ("red", "raw_poultry")) for t in range(3, 8)
    ]
    assert [e for e, _ in board_run(engine(check_boards=True), steps)] == [BOARD_ASSIGNED]
    strict = engine(check_boards=True, board_exact_food=True)
    assert [e for e, _ in board_run(strict, steps)] == [BOARD_ASSIGNED, CROSS_CONTAMINATION]


def test_brief_misreading_does_not_alert() -> None:
    eng = engine(check_boards=True)
    steps = [(t, ("red", "raw_meat")) for t in range(0, 3)]
    steps += [(3, ("red", "vegetables")), (4, None), (5, ("red", "raw_meat"))]
    assert [e for e, _ in board_run(eng, steps)] == [BOARD_ASSIGNED]


def test_board_memory_survives_restarts(tmp_path: Path) -> None:
    path = tmp_path / "board_colours.json"
    board_run(_with_memory(path), [(0, ("red", "raw_fish"))])
    reloaded = BoardMemory(path)
    assert reloaded.assigned == {"red": "raw_fish"}
    eng = RulesEngine(ZoneMap([], 100, 100), RuleSettings(check_boards=True, board_persist_s=0), reloaded)
    assert [e for e, _ in board_run(eng, [(0, ("red", "cheese"))])] == [CROSS_CONTAMINATION]
    reloaded.forget()
    assert BoardMemory(path).assigned == {}


def _with_memory(path: Path) -> RulesEngine:
    return RulesEngine(
        ZoneMap([], 100, 100), RuleSettings(check_boards=True, board_persist_s=0), BoardMemory(path)
    )


def test_handwash_rules_need_a_sink_zone() -> None:
    """Without a sink in view CleanScan cannot know whether anyone washed, so it does not accuse them."""
    settings = RuleSettings(persist_s=2, cooldown_s=60, handwash_every_s=10)
    eng = RulesEngine(ZoneMap([PREP], 100, 100), settings)
    assert not eng.watch_handwash
    assert run(eng, [(t, AT_PREP) for t in range(0, 30)]) == []

    eng.set_zone_map(ZoneMap([SINK, PREP], 100, 100))  # a sink marked later, e.g. on the live page
    assert eng.watch_handwash
    assert run(eng, [(t, AT_PREP) for t in range(30, 40)]) == [NO_HANDWASH]


def test_handwash_rule_can_be_forced_on_without_a_sink() -> None:
    settings = RuleSettings(persist_s=2, cooldown_s=60, require_handwash_before_prep=True)
    eng = RulesEngine(ZoneMap([PREP], 100, 100), settings)
    assert run(eng, [(t, AT_PREP) for t in range(0, 5)]) == [NO_HANDWASH]


def test_config_defaults(tmp_path: Path) -> None:
    path = tmp_path / "cam.yaml"
    path.write_text(
        "camera: Back kitchen\nsource: rtsp://cam/stream\n"
        "zones:\n  - {name: hand sink, kind: sink, polygon: [[0, 0], [0.2, 0], [0.2, 0.3]]}\n"
    )
    cam = load_config(path)
    assert cam.source == "rtsp://cam/stream"
    assert cam.rules == RuleSettings()  # every check is off until the config turns it on
    assert [z.name for z in cam.zones] == ["hand sink", WHOLE_VIEW.name]  # no prep zone: the whole picture

    path.write_text("zones:\n  - {name: counter, kind: prep, polygon: [[0, 0], [1, 0], [1, 1]]}\n")
    assert [z.name for z in load_config(path).zones] == ["counter"]
