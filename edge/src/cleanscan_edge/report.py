"""Build a single-file HTML hygiene report from one or more camera output folders."""

from __future__ import annotations

import base64
import html
import json
import time
from pathlib import Path

from cleanscan_edge.alerts import read_events, read_feedback
from cleanscan_edge.notify import VERDICTS
from cleanscan_edge.rules import BOARD_ASSIGNED, FOOD_NAMES

CSS = """
:root { --ink:#1f2a44; --muted:#5b6478; --bg:#f6f8f7; --card:#fff; --line:#e3e7ea;
        --green:#3c9a3c; --red:#c8323b; --amber:#c98a00; }
* { box-sizing: border-box; }
body { margin:0; font:15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; color:var(--ink); background:var(--bg); }
main { max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }
h1 { margin:0; font-size:28px; } h2 { margin:40px 0 12px; font-size:20px; }
.sub { color:var(--muted); margin:4px 0 24px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px; }
.kpi b { display:block; font-size:30px; } .kpi span { color:var(--muted); font-size:13px; }
.kpi.bad b { color:var(--red); } .kpi.good b { color:var(--green); }
table { width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line);
        border-radius:12px; overflow:hidden; }
th, td { text-align:left; padding:10px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
th { font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); background:#fafbfb; }
.tag { display:inline-block; padding:2px 8px; border-radius:999px; font-size:12px; color:#fff; }
.tag.violation { background:var(--red); } .tag.info { background:var(--green); }
.verdict { color:var(--muted); }
.shots { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; }
figure { margin:0; background:var(--card); border:1px solid var(--line); border-radius:12px; overflow:hidden; }
figure img { width:100%; display:block; } figcaption { padding:8px 12px; font-size:13px; }
.wrap { overflow-x:auto; border-radius:12px; }
.note { color:var(--muted); font-size:13px; margin-top:32px; border-top:1px solid var(--line); padding-top:16px; }
"""


def _img(path: Path) -> str:
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:image/jpeg;base64,{data}" alt="Alert snapshot">'


def _who(event: dict, fallback: str) -> str:
    return f"person #{event['track_id']}" if event.get("track_id") is not None else fallback


def _verdict(event: dict, feedback: dict[str, dict]) -> str:
    answer = feedback.get(event.get("snapshot", ""))
    if answer is None:
        return ""
    return f"{VERDICTS[answer['verdict']]} by {html.escape(answer['by'])}"


def _first_use(camera_dir: Path, events: list[dict], colour: str) -> str:
    """Thumbnail of the moment a board colour was learned in this run, if it was."""
    for e in events:
        if e["type"] == BOARD_ASSIGNED and e["message"].lower().startswith(colour) and e.get("snapshot"):
            return f"<div style='max-width:240px'>{_img(camera_dir / e['snapshot'])}</div>t={e['timestamp_s']:.1f}s"
    return "earlier run"


def _minutes(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 60 else f"{seconds / 60:.0f} min"


def _wash_rate(summaries: list[dict]) -> str | None:
    """Hand-washes per staff-hour over several cameras, or None with under 10 min of staff time."""
    stats = [s["hand_wash"] for s in summaries if s.get("hand_wash")]
    staff_min = sum(w["staff_minutes"] for w in stats)
    if staff_min < 10:
        return None
    return f"{sum(w['washes'] for w in stats) / (staff_min / 60):.1f}"


def summary_text(camera_dirs: list[Path]) -> str:
    """Short plain-text summary of a run, for a Telegram message."""
    summaries = [json.loads((d / "summary.json").read_text()) for d in camera_dirs]
    lines = ["📋 CleanScan run finished"]
    for s in summaries:
        n = sum(s["alerts"].values())
        found = ", ".join(f"{c}× {s['alert_labels'][k].lower()}" for k, c in s["alerts"].items())
        lines.append(
            f"• {s['camera']} ({_minutes(s['duration_s'])}): {n} alert(s)" + (f": {found}" if found else "")
        )
    total = sum(sum(s["alerts"].values()) for s in summaries)
    washes = sum(s["hand_washes"] for s in summaries)
    lines.append(f"Total: {total} alert(s), {washes} hand-wash(es) recorded.")
    if rate := _wash_rate(summaries):
        lines.append(f"🧼 {rate} hand-washes per staff-hour.")
    learned = {c: f for s in summaries for c, f in (s.get("boards") or {}).items()}
    if learned:
        lines.append("🔪 Boards: " + ", ".join(f"{c} = {FOOD_NAMES[f]}" for c, f in learned.items()))
    return "\n".join(lines)


def build_report(camera_dirs: list[Path], out: Path, title: str = "Kitchen hygiene report") -> Path:
    cameras = []
    for d in camera_dirs:
        summary_path = d / "summary.json"
        if summary_path.exists():
            cameras.append((d, json.loads(summary_path.read_text()), read_events(d / "events.jsonl")))
    feedback = {d: read_feedback(d) for d, _, _ in cameras}

    people = sum(s["people_seen"] for _, s, _ in cameras)
    washes = sum(s["hand_washes"] for _, s, _ in cameras)
    violations = [(d, e) for d, _, evs in cameras for e in evs if e["severity"] == "violation"]
    minutes = sum(s["duration_s"] for _, s, _ in cameras) / 60

    false_alarms = sum(r["verdict"] == "false_alarm" for fb in feedback.values() for r in fb.values())
    rows = []
    for d, s, evs in cameras:
        for e in evs:
            rows.append(
                f"<tr><td>{html.escape(s['camera'])}</td><td>{e['timestamp_s']:.1f}s</td>"
                f"<td><span class='tag {e['severity']}'>{e['severity']}</span></td>"
                f"<td>{html.escape(e['message'])}</td><td>{_who(e, '—')}</td>"
                f"<td>{html.escape(e.get('zone') or '')}</td><td>{_verdict(e, feedback[d])}</td></tr>"
            )
    wash_rows = "".join(
        f"<tr><td>{html.escape(s['camera'])}</td><td>{w['washes']}</td>"
        f"<td>{w['staff_minutes']:g} min</td><td>{_wash_rate([s]) or '—'}</td>"
        f"<td>{_minutes(w['longest_without_wash_s'])}</td></tr>"
        for _, s, _ in cameras
        if (w := s.get("hand_wash"))
    )
    board_rows = "".join(
        f"<tr><td>{html.escape(s['camera'])}</td><td>{html.escape(colour)}</td>"
        f"<td>{html.escape(FOOD_NAMES[food])}</td><td>{_first_use(d, evs, colour)}</td></tr>"
        for d, s, evs in cameras
        for colour, food in (s.get("boards") or {}).items()
    )
    boards_section = (
        f"""<h2>Cutting boards</h2>
<div class="wrap"><table><tr><th>Camera</th><th>Board colour</th><th>Used for</th><th>First use</th></tr>
{board_rows}</table></div>
<p class="sub">Learned from each colour's first use. Using a board for food on the other side of
raw (meat, poultry, fish) / ready-to-eat raises a cross-contamination alert.</p>"""
        if board_rows
        else ""
    )
    cams = "".join(
        f"<tr><td>{html.escape(s['camera'])}</td><td>{s['duration_s']}s</td><td>{s['people_seen']}</td>"
        f"<td>{s['hand_washes']}</td><td>{sum(s['alerts'].values())}</td>"
        f"<td>{html.escape(', '.join(s.get('checks', [])))}</td></tr>"
        for _, s, _ in cameras
    )
    shots = "".join(
        f"<figure>{_img(d / e['snapshot'])}<figcaption><b>{html.escape(e['message'])}</b><br>"
        f"{html.escape(e['camera'])} · {_who(e, 'zone ' + html.escape(e.get('zone') or ''))} · t={e['timestamp_s']:.1f}s"
        f"<br><span class='verdict'>{_verdict(e, feedback[d])}</span></figcaption></figure>"
        for d, e in violations
        if e.get("snapshot")
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleanScan report</title><style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1>
<p class="sub">Generated by CleanScan on {time.strftime("%d %b %Y, %H:%M")} ·
{len(cameras)} camera(s) · {minutes:.1f} min of video analysed</p>
<div class="kpis">
  <div class="kpi"><b>{people}</b><span>person tracks</span></div>
  <div class="kpi good"><b>{washes}</b><span>hand-washes recorded</span></div>
  <div class="kpi {"bad" if violations else "good"}"><b>{len(violations)}</b><span>violations flagged</span></div>
  <div class="kpi"><b>{false_alarms}</b><span>marked false alarm in Telegram</span></div>
</div>
<h2>Cameras</h2>
<div class="wrap"><table><tr><th>Camera</th><th>Video</th><th>Person tracks</th><th>Hand-washes</th><th>Violations</th>
<th>Checks</th></tr>{cams}</table></div>
<h2>Hand-washing</h2>
<div class="wrap"><table><tr><th>Camera</th><th>Hand-washes</th><th>Staff time on camera</th>
<th>Washes per staff-hour</th><th>Longest anyone went without washing</th></tr>{wash_rows}</table></div>
<p class="sub">A wash counts when someone's hands stay at the sink long enough (20 s by default). The rate
needs at least 10 minutes of staff time on camera. People are anonymous, so "longest without washing" is
per continuous stay in view, not per shift.</p>
{boards_section}
<h2>Violation snapshots</h2>
<div class="shots">{shots or "<p>No violations flagged.</p>"}</div>
<h2>Event log</h2>
<div class="wrap"><table><tr><th>Camera</th><th>Time</th><th>Type</th><th>Event</th><th>Person</th><th>Zone</th>
<th>Manager</th></tr>
{"".join(rows) or "<tr><td colspan=7>No events.</td></tr>"}</table></div>
<p class="note">Faces are pixelated on every stored image. Person numbers are anonymous track IDs, not
identities; one person can get several IDs if they are briefly hidden, so track counts overstate headcount. Alerts are prompts for a manager to check, not proof of a violation. The head-covering, glove,
sink, bin and cutting-board checks are zero-shot models measured on small test sets (ml/EVAL.md); the bin check misses most full outdoor bins.</p>
</main></body></html>"""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out
