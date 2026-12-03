"""`cleanscan-edge setup`: a local page that sets up alerts and cameras without editing files.

The owner pastes the Telegram bot token, picks their chat, connects a camera
(found on the network, or typed in), picks the hand-wash sink and the bins
among the numbered boxes CleanScan found, and ticks the checks to run. Nothing
is drawn: a sink or bin the finder missed is marked with one tap, and the whole
picture counts as food prep. The page writes `.env` and `cameras/<name>.yaml`;
`cleanscan-edge run --config cameras/<name>.yaml` then starts monitoring.

It is a page on this computer and not a Telegram conversation because camera
passwords should not sit in a chat history, and because picking the sink needs
the picture. The server listens on 127.0.0.1 only and accepts requests only
from its own page.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import yaml

from cleanscan_edge import discover
from cleanscan_edge.detectors.zone_finder import TAP_THRESHOLD, FoundZone, merge, zone_at
from cleanscan_edge.notify import API, chats_in

TOKEN_FORMAT = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{30,}$")
# The checks the page offers, ticked or not at first, with a hint where the answer depends on
# the kitchen. Every kitchen needs the first three; gloves and boards only some.
CHECKS = {
    "check_head_covering": {"label": "Hairnet or cap while preparing food", "on": True},
    "check_sink_clear": {"label": "Hand-wash sink kept clear of dishes and food", "on": True},
    "check_bin_full": {"label": "Bins not overflowing", "on": True},
    "check_gloves": {
        "label": "Gloves while preparing food",
        "on": False,
        "hint": "Tick if staff make food by hand that is not cooked afterwards, such as sandwiches or salads.",
    },
    "check_boards": {
        "label": "Colour-coded cutting boards not mixed up",
        "on": False,
        "hint": "Tick if the kitchen uses boards of different colours for different foods.",
    },
}

Rect = list[float]  # x1, y1, x2, y2 as fractions of the picture


def read_env(path: Path) -> dict[str, str]:
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip("'\"")
    return values


def update_env(path: Path, values: dict[str, str]) -> None:
    """Set KEY=value lines in a .env file, keeping its other lines; readable by this user only."""
    lines = path.read_text().splitlines() if path.exists() else []
    left = dict(values)
    out = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line and not line.lstrip().startswith("#") else None
        out.append(f"{key}={left.pop(key)}" if key in left else line)
    out += [f"{key}={value}" for key, value in left.items()]
    path.write_text("\n".join(out) + "\n")
    path.chmod(0o600)
    os.environ.update(values)


def telegram_call(token: str, method: str, fields: dict | None = None, timeout: float = 20) -> dict:
    request = urllib.request.Request(
        API.format(token=token, method=method),
        data=json.dumps(fields or {}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        return json.loads(error.read() or b"{}") or {"ok": False}


def _polygon(rect: Rect) -> list[list[float]]:
    x1, y1, x2, y2 = (round(min(1.0, max(0.0, float(v))), 3) for v in rect)
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 < 0.02 or y2 - y1 < 0.02:
        raise ValueError("A zone is too small.")
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def build_config(
    name: str,
    source: str,
    checks: dict[str, bool],
    wash_every_min: int | None,
    hand_sink: Rect | None,
    bins: list[Rect],
) -> dict:
    """The camera config as a dict for YAML. No prep zone is written, so the whole picture counts
    as food prep. Checks that need a zone the owner did not mark are turned off, so a camera never
    watches the whole picture for a sink or bin it cannot see."""
    zones = []
    if hand_sink is not None:
        zones.append({"name": "hand-wash sink", "kind": "sink", "polygon": _polygon(hand_sink)})
    for i, rect in enumerate(bins, 1):
        zones.append(
            {"name": f"bin {i}" if len(bins) > 1 else "bin", "kind": "bin", "polygon": _polygon(rect)}
        )
    rules = {key: bool(checks.get(key, check["on"])) for key, check in CHECKS.items()}
    rules["check_sink_clear"] = rules["check_sink_clear"] and hand_sink is not None
    rules["check_bin_full"] = rules["check_bin_full"] and bool(bins)
    rules["handwash_every_s"] = wash_every_min * 60 if wash_every_min and hand_sink is not None else None
    return {"camera": name, "source": source, "zones": zones, "rules": rules}


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "camera"


class _Dumper(yaml.SafeDumper):
    """Block style, except a polygon's points stay on one line, as in the hand-written configs."""


_Dumper.add_representer(
    tuple, lambda dumper, value: dumper.represent_sequence("tag:yaml.org,2002:seq", value, flow_style=True)
)


def write_config(config: dict, cameras_dir: Path) -> Path:
    cameras_dir.mkdir(parents=True, exist_ok=True)
    path = cameras_dir / f"{slug(config['camera'])}.yaml"
    header = (
        f"# Written by `cleanscan-edge setup` on {time.strftime('%Y-%m-%d %H:%M')}.\n"
        "# The source address may contain the camera's password: keep this file private.\n"
        "# The whole picture counts as food prep; to limit it, add a zone with kind: prep.\n"
    )
    zones = [{**z, "polygon": tuple(tuple(p) for p in z["polygon"])} for z in config["zones"]]
    text = yaml.dump({**config, "zones": zones}, Dumper=_Dumper, sort_keys=False, allow_unicode=True)
    path.write_text(header + text)
    path.chmod(0o600)
    return path


def _load_zone_finder():
    from cleanscan_edge.detectors.zone_finder import ZoneFinder

    return ZoneFinder()


class Wizard:
    """What the page has set up so far. Network, camera and model access are passed in for tests."""

    def __init__(
        self,
        env_path: Path = Path(".env"),
        cameras_dir: Path = Path("cameras"),
        telegram: Callable[..., dict] = telegram_call,
        find_cameras: Callable[[], list[discover.Camera]] = discover.ws_discover,
        connect: Callable[..., discover.Connection] = discover.connect,
        zone_finder: Callable[[], object] | None = _load_zone_finder,
    ) -> None:
        self.env_path = env_path
        self.cameras_dir = cameras_dir
        self.telegram = telegram
        self.find_cameras = find_cameras
        self.connect = connect
        self.token: str | None = None
        self.camera: discover.Connection | None = None
        # Every box the finder saw in this camera's picture, weak ones too, for taps.
        self.candidates: list[FoundZone] = []
        self.lock = threading.Lock()
        self.finder = None
        self.finder_error: str | None = None if zone_finder else "turned off"
        self._finder_thread = None
        if zone_finder is not None:
            self._finder_thread = threading.Thread(target=self._load_finder, args=(zone_finder,), daemon=True)
            self._finder_thread.start()

    def _load_finder(self, factory: Callable[[], object]) -> None:
        try:
            self.finder = factory()
        except Exception as error:  # no model download, no memory: the owner can still tap zones
            self.finder_error = f"{type(error).__name__}: {error}"

    # Telegram -------------------------------------------------------------------------------

    def state(self) -> dict:
        env = read_env(self.env_path)
        saved = sorted(p.stem for p in self.cameras_dir.glob("*.yaml")) if self.cameras_dir.is_dir() else []
        return {
            "telegram": bool(env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID")),
            "checks": CHECKS,
            "saved": saved,
            "cameras_dir": str(self.cameras_dir),
        }

    def check_token(self, token: str) -> dict:
        token = token.strip()
        if not TOKEN_FORMAT.match(token):
            raise ValueError("That does not look like a bot token. It looks like 123456789:AAE... ")
        try:
            answer = self.telegram(token, "getMe")
        except OSError:
            raise ValueError("Cannot reach Telegram. Check the internet connection.") from None
        if not answer.get("ok"):
            raise ValueError("Telegram does not know this token. Copy it again from @BotFather.")
        self.token = token
        username = answer["result"].get("username", "")
        return {"bot": answer["result"].get("first_name", username), "link": f"https://t.me/{username}"}

    def find_chats(self) -> dict:
        if self.token is None:
            raise ValueError("Check the bot token first.")
        answer = self.telegram(self.token, "getUpdates", {"allowed_updates": ["message"]})
        return {"chats": [{"id": i, "name": n} for i, n in chats_in(answer.get("result", [])).items()]}

    def save_chat(self, chat_id: str) -> dict:
        if self.token is None:
            raise ValueError("Check the bot token first.")
        if not re.fullmatch(r"-?\d+", str(chat_id)):
            raise ValueError("Pick a chat.")
        update_env(self.env_path, {"TELEGRAM_BOT_TOKEN": self.token, "TELEGRAM_CHAT_ID": str(chat_id)})
        return {"env": str(self.env_path)}

    def send_test(self) -> dict:
        env = read_env(self.env_path)
        token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
        if not (token and chat):
            raise ValueError("Telegram is not set up yet.")
        text = "✅ CleanScan is connected. Hygiene alerts will arrive in this chat."
        return {"sent": bool(self.telegram(token, "sendMessage", {"chat_id": chat, "text": text}).get("ok"))}

    # Cameras and zones ----------------------------------------------------------------------

    def cameras(self) -> dict:
        return {
            "cameras": [
                {"address": c.address, "host": c.host, "name": c.name, "hardware": c.hardware}
                for c in self.find_cameras()
            ]
        }

    def connect_camera(self, address: str, user: str, password: str) -> dict:
        connection = self.connect(address, user, password)
        with self.lock:
            self.camera = connection
            self.candidates = []
        h, w = connection.frame.shape[:2]
        return {"how": connection.how, "uri": discover.hide_password(connection.uri), "width": w, "height": h}

    def frame_jpeg(self) -> bytes | None:
        with self.lock:
            if self.camera is None:
                return None
            image = self.camera.frame
        scale = min(1.0, 1280 / image.shape[1])
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return jpeg.tobytes() if ok else None

    def find_zones(self) -> dict:
        if self.camera is None:
            raise ValueError("Connect a camera first.")
        if self._finder_thread is not None:
            self._finder_thread.join(600)
        if self.finder is None:
            return {
                "zones": [],
                "note": "Automatic finding is not available. Tap the sink and bins yourself.",
            }
        with self.lock:
            frame = self.camera.frame
        # One pass at the low tap threshold; the numbered boxes are the ones above the usual one.
        candidates = self.finder.boxes(frame, TAP_THRESHOLD)
        with self.lock:
            if self.camera is not None and self.camera.frame is frame:
                self.candidates = candidates
        found = merge([z for z in candidates if z.score >= self.finder.threshold])
        return {"zones": [{"kind": z.kind, "box": list(z.box), "score": z.score} for z in found]}

    def tap(self, kind: str, x: float, y: float) -> dict:
        """The zone for a sink or bin the owner tapped at (x, y), fractions of the picture."""
        if self.camera is None:
            raise ValueError("Connect a camera first.")
        if kind not in ("sink", "bin") or not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("Tap inside the picture.")
        with self.lock:
            height, width = self.camera.frame.shape[:2]
            candidates = list(self.candidates)
        return {"box": list(zone_at(x, y, kind, candidates, width / height))}

    def save(self, answers: dict) -> dict:
        if self.camera is None:
            raise ValueError("Connect a camera first.")
        name = str(answers.get("name") or "").strip()
        if not name:
            raise ValueError("Give the camera a name, for example Main kitchen.")
        wash = answers.get("wash_every_min")
        config = build_config(
            name=name,
            source=self.camera.uri,
            checks=dict(answers.get("checks") or {}),
            wash_every_min=int(wash) if wash else None,
            hand_sink=answers.get("hand_sink"),
            bins=list(answers.get("bins") or []),
        )
        path = write_config(config, self.cameras_dir)
        return {"path": str(path), "command": f"uv run --project edge cleanscan-edge run --config {path}"}


def make_server(wizard: Wizard, port: int = 8766) -> ThreadingHTTPServer:
    page = PAGE.encode()
    routes: dict[str, Callable[[dict], dict]] = {
        "/api/telegram/token": lambda r: wizard.check_token(str(r.get("token", ""))),
        "/api/telegram/chats": lambda r: wizard.find_chats(),
        "/api/telegram/save": lambda r: wizard.save_chat(str(r.get("chat_id", ""))),
        "/api/telegram/test": lambda r: wizard.send_test(),
        "/api/cameras/find": lambda r: wizard.cameras(),
        "/api/camera": lambda r: wizard.connect_camera(
            str(r.get("address", "")), str(r.get("user", "")), str(r.get("password", ""))
        ),
        "/api/zones/find": lambda r: wizard.find_zones(),
        "/api/zones/tap": lambda r: wizard.tap(str(r.get("kind", "")), float(r["x"]), float(r["y"])),
        "/api/save": wizard.save,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, value: dict, status: int = 200) -> None:
            self._send(json.dumps(value).encode(), "application/json", status)

        def _from_own_page(self) -> bool:
            """Refuse other websites (a page may send requests to 127.0.0.1) and DNS rebinding."""
            port_now = self.server.server_address[1]
            own = {f"127.0.0.1:{port_now}", f"localhost:{port_now}"}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in own and (origin is None or origin.split("//", 1)[-1] in own)

        def do_GET(self) -> None:  # noqa: N802 (http.server name)
            if not self._from_own_page():
                self._send(b"forbidden", "text/plain", 403)
            elif self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif self.path == "/api/state":
                self._json(wizard.state())
            elif self.path.startswith("/api/frame.jpg") and (jpeg := wizard.frame_jpeg()) is not None:
                self._send(jpeg, "image/jpeg")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:  # noqa: N802
            route = routes.get(self.path)
            length = int(self.headers.get("Content-Length", 0))
            if not self._from_own_page() or not self.headers.get("Content-Type", "").startswith(
                "application/json"
            ):
                self._send(b"forbidden", "text/plain", 403)
                return
            if route is None or length > 100_000:
                self._send(b"bad request", "text/plain", 400)
                return
            try:
                request = json.loads(self.rfile.read(length) or b"{}")
                self._json(route(request))
            except (ValueError, TypeError, KeyError, OSError) as error:
                self._json({"error": str(error) or type(error).__name__}, 400)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleanScan setup</title>
<style>
  :root { --ink:#1f2a44; --muted:#5b6478; --bg:#f6f8f7; --card:#fff; --line:#e3e7ea; --blue:#2f6fdb;
          --red:#c8323b; --green:#1f8a4c; --sink:#2f6fdb; --bin:#28a028; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.5 -apple-system, system-ui, sans-serif; color:var(--ink); background:var(--bg); }
  main { max-width:900px; margin:0 auto; padding:16px; }
  h1 { font-size:22px; margin:8px 0 4px; } .sub { color:var(--muted); margin:0 0 16px; }
  section { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin:0 0 14px; }
  section h2 { font-size:17px; margin:0 0 8px; } section h2 span { color:var(--muted); font-weight:400; }
  section.off { opacity:.45; pointer-events:none; }
  label { display:block; margin:6px 0; } .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  input[type=text], input[type=password], select { font:inherit; padding:7px 10px; border:1px solid var(--line);
          border-radius:8px; min-width:0; }
  input.wide { flex:1 1 260px; }
  button { font:inherit; padding:7px 14px; border-radius:8px; border:1px solid var(--line); background:#fff; cursor:pointer; }
  button.main { background:var(--blue); color:#fff; border-color:var(--blue); }
  .hint { color:var(--muted); font-size:13px; } .err { color:var(--red); } .ok { color:var(--green); }
  .pic { position:relative; margin:10px 0; user-select:none; }
  .pic img { width:100%; display:block; border-radius:6px; background:#000; -webkit-user-drag:none; }
  .pic.tapping img { cursor:crosshair; outline:3px solid var(--blue); }
  .zone { position:absolute; border:2px dashed; pointer-events:none; }
  .zone b { position:absolute; left:-2px; top:-22px; font-size:12px; color:#fff; padding:1px 6px; border-radius:4px; white-space:nowrap; }
  .zone.chosen { border-style:solid; border-width:3px; }
  .sink { border-color:var(--sink); } .sink b { background:var(--sink); }
  .bin { border-color:var(--bin); } .bin b { background:var(--bin); }
  .check-hint { display:block; margin:0 0 6px 24px; }
  fieldset { border:1px solid var(--line); border-radius:8px; margin:10px 0; padding:8px 12px; }
  legend { font-weight:600; padding:0 4px; }
  code { background:#eef1f4; padding:2px 6px; border-radius:4px; word-break:break-all; }
  ul.found { list-style:none; padding:0; margin:6px 0; } ul.found li { margin:4px 0; }
</style></head><body><main>
<h1>Set up CleanScan</h1>
<p class="sub">This page runs on this computer only. Camera passwords and the bot token are saved in files here and are not sent anywhere else.</p>

<section id="s-telegram">
  <h2>1. Alerts in Telegram <span>(you can skip this and do it later)</span></h2>
  <div id="tg-done" hidden><p class="ok">Telegram alerts are set up.</p>
    <div class="row"><button id="tg-test">Send a test message</button><button id="tg-redo">Set up again</button><span id="tg-test-msg"></span></div></div>
  <div id="tg-steps">
    <p>In Telegram, open <b>@BotFather</b>, send <code>/newbot</code>, give the bot any name, and paste the token it gives you here.</p>
    <div class="row"><input id="tg-token" class="wide" type="password" placeholder="123456789:AAE..." autocomplete="off">
      <button id="tg-check">Check token</button></div>
    <p id="tg-msg"></p>
    <div id="tg-chat" hidden>
      <p>Now open <a id="tg-link" target="_blank" rel="noopener"></a> in Telegram and send it any message (or add the bot to your managers' group and write there). Then:</p>
      <div class="row"><button id="tg-find">Find my chat</button></div>
      <ul class="found" id="tg-chats"></ul>
    </div>
  </div>
</section>

<section id="s-camera">
  <h2>2. Camera</h2>
  <div class="row"><button id="cam-find">Find cameras on this network</button><span class="hint" id="cam-find-msg"></span></div>
  <ul class="found" id="cam-list"></ul>
  <p class="hint">Or type the camera's IP address (from the router's list of devices), an rtsp:// address, or a video file to try CleanScan without a camera.</p>
  <div class="row"><input id="cam-address" class="wide" type="text" placeholder="192.168.1.64">
    <input id="cam-user" type="text" placeholder="user name" autocomplete="off" size="12">
    <input id="cam-pass" type="password" placeholder="password" autocomplete="off" size="12">
    <button id="cam-connect" class="main">Connect</button></div>
  <p id="cam-msg"></p>
</section>

<section id="s-zones" class="off">
  <h2>3. What the camera sees</h2>
  <p id="zone-msg" class="hint"></p>
  <div class="pic" id="pic"><img id="frame" alt="Camera picture"><div id="boxes"></div></div>
  <p class="hint" id="tap-hint"></p>
  <fieldset><legend>Which sink do staff wash their hands in?</legend>
    <div id="sink-choices"></div>
    <p class="hint">Only this sink counts for hand-washing. A dish sink must not be picked, or rinsing dishes would count as washing hands.</p></fieldset>
  <fieldset><legend>Which bins should CleanScan watch for overflowing?</legend>
    <div id="bin-choices"></div>
    <div class="row"><button id="tap-bin">Tap a bin CleanScan missed</button></div></fieldset>
</section>

<section id="s-checks" class="off">
  <h2>4. Checks</h2>
  <div id="checks"></div>
  <fieldset><legend>Hand-washing</legend>
    <div id="wash-off" class="hint" hidden>No hand-wash sink in this picture, so hand-washing is not checked on this camera.</div>
    <div id="wash-on">
      <label><input type="radio" name="wash" value="" checked> Before starting food prep</label>
      <label><input type="radio" name="wash" value="30"> Before food prep and then every 30 minutes</label>
      <label><input type="radio" name="wash" value="60"> Before food prep and then every 60 minutes</label></div></fieldset>
  <div class="row"><label>Camera name <input id="cam-name" type="text" value="Main kitchen"></label>
    <button id="save" class="main">Save camera</button></div>
  <p id="save-msg"></p>
  <div id="done" hidden><p class="ok">Saved to <code id="done-path"></code>. Start monitoring with:</p>
    <p><code id="done-cmd"></code></p>
    <p class="hint">To add another camera, connect it above and save it under a different name.</p></div>
</section>

<script>
const $ = id => document.getElementById(id);
let state = null, found = [], tapped = {sink: null, bins: []}, mode = null;

async function api(path, body) {
  const res = await fetch(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {})});
  const data = await res.json().catch(() => ({error: 'CleanScan setup stopped (terminal closed?)'}));
  if (!res.ok || data.error) throw new Error(data.error || res.statusText);
  return data;
}
function say(el, text, cls) { el.textContent = text; el.className = cls || ''; }
function busy(button, on, text) { button.disabled = on; if (text) button.textContent = text; }

// 1. Telegram
async function loadState() {
  state = await (await fetch('/api/state')).json();
  $('tg-done').hidden = !state.telegram; $('tg-steps').hidden = state.telegram;
  if (!$('checks').childElementCount) setChecks();
}
$('tg-redo').onclick = () => { $('tg-done').hidden = true; $('tg-steps').hidden = false; };
$('tg-check').onclick = async () => {
  busy($('tg-check'), true);
  try {
    const r = await api('/api/telegram/token', {token: $('tg-token').value});
    say($('tg-msg'), `Token works: the bot is called ${r.bot}.`, 'ok');
    $('tg-link').href = r.link; $('tg-link').textContent = r.link; $('tg-chat').hidden = false;
  } catch (e) { say($('tg-msg'), e.message, 'err'); }
  busy($('tg-check'), false);
};
$('tg-find').onclick = async () => {
  const list = $('tg-chats'); list.innerHTML = '';
  try {
    const r = await api('/api/telegram/chats');
    if (!r.chats.length) { list.innerHTML = '<li class="hint">No messages yet. Send the bot a message, then click again.</li>'; return; }
    for (const chat of r.chats) {
      const li = document.createElement('li'), b = document.createElement('button');
      b.textContent = `Send alerts to ${chat.name || chat.id}`;
      b.onclick = async () => {
        try { await api('/api/telegram/save', {chat_id: chat.id}); await loadState(); }
        catch (e) { say($('tg-msg'), e.message, 'err'); }
      };
      li.append(b); list.append(li);
    }
  } catch (e) { say($('tg-msg'), e.message, 'err'); }
};
$('tg-test').onclick = async () => {
  try { const r = await api('/api/telegram/test'); say($('tg-test-msg'), r.sent ? 'Sent. Check Telegram.' : 'Telegram refused it: set up again.', r.sent ? 'ok' : 'err'); }
  catch (e) { say($('tg-test-msg'), e.message, 'err'); }
};

// 2. Camera
$('cam-find').onclick = async () => {
  busy($('cam-find'), true); say($('cam-find-msg'), 'Looking for 3 seconds ...', 'hint');
  const list = $('cam-list'); list.innerHTML = '';
  try {
    const r = await api('/api/cameras/find');
    say($('cam-find-msg'), r.cameras.length ? `Found ${r.cameras.length}. Pick one and type its password.`
      : 'No camera answered. Some cameras have ONVIF turned off: type the address below instead.', 'hint');
    for (const cam of r.cameras) {
      const li = document.createElement('li'), b = document.createElement('button');
      b.textContent = [cam.name || 'Camera', cam.hardware, cam.host].filter(Boolean).join(' · ');
      b.onclick = () => { $('cam-address').value = cam.address; $('cam-user').focus(); };
      li.append(b); list.append(li);
    }
  } catch (e) { say($('cam-find-msg'), e.message, 'err'); }
  busy($('cam-find'), false);
};
$('cam-connect').onclick = async () => {
  busy($('cam-connect'), true, 'Connecting ...'); say($('cam-msg'), 'This can take up to a minute for a camera without ONVIF.', 'hint');
  try {
    const r = await api('/api/camera', {address: $('cam-address').value, user: $('cam-user').value, password: $('cam-pass').value});
    say($('cam-msg'), `Connected: ${r.uri}`, 'ok');
    $('frame').src = '/api/frame.jpg?' + Date.now();
    $('s-zones').classList.remove('off'); $('s-checks').classList.remove('off');
    found = []; tapped = {sink: null, bins: []}; stopTap(); say($('tap-hint'), ''); render(); findZones();
  } catch (e) { say($('cam-msg'), e.message, 'err'); }
  busy($('cam-connect'), false, 'Connect');
};

// 3. Zones: the owner picks among numbered boxes, or taps what CleanScan missed. Nothing is drawn.
async function findZones() {
  say($('zone-msg'), 'Looking for sinks and bins in the picture ... (the first time takes about a minute)', 'hint');
  try {
    const r = await api('/api/zones/find');
    found = r.zones.map(z => ({...z}));
    let s = 0, b = 0; for (const z of found) z.label = z.kind === 'sink' ? `Sink ${++s}` : `Bin ${++b}`;
    say($('zone-msg'), r.note || (found.length ? 'The numbered boxes are what CleanScan found. Answer the questions below; if it missed something, you can tap it in the picture.'
      : 'CleanScan found no sink or bin here. If one is in the picture, you can tap it.'), 'hint');
  } catch (e) { say($('zone-msg'), e.message, 'err'); }
  render();
}
function choices() {
  const sinks = found.filter(z => z.kind === 'sink'), bins = found.filter(z => z.kind === 'bin');
  const sc = $('sink-choices'), was = (document.querySelector('input[name=sink]:checked') || {}).value;
  sc.innerHTML = '';
  const opt = (value, text) => {
    const l = document.createElement('label'), i = document.createElement('input');
    i.type = 'radio'; i.name = 'sink'; i.value = value; i.checked = value === was;
    i.onchange = () => { if (value === 'tap' && !tapped.sink) startTap('sink'); else if (mode === 'sink') stopTap(); render(); };
    l.append(i, ' ' + text); sc.append(l); return l;
  };
  sinks.forEach(z => opt(z.label, z.label));
  const mine = opt('tap', tapped.sink ? 'The sink I tapped' : 'CleanScan missed it: I will tap it in the picture');
  if (tapped.sink) {
    const again = document.createElement('button'); again.textContent = 'Tap again';
    again.onclick = e => { e.preventDefault(); document.querySelector('input[name=sink][value=tap]').checked = true; startTap('sink'); };
    mine.append(' ', again);
  }
  opt('none', 'It is not in this picture');
  const bc = $('bin-choices'), ticked = new Set([...document.querySelectorAll('input[name=bin]:checked')].map(i => i.value));
  bc.innerHTML = bins.length || tapped.bins.length ? '' : '<p class="hint">No bin found.</p>';
  bins.forEach(z => {
    const l = document.createElement('label'), i = document.createElement('input');
    i.type = 'checkbox'; i.name = 'bin'; i.value = z.label; i.checked = ticked.has(z.label); i.onchange = render;
    l.append(i, ` ${z.label} is a bin to watch`); bc.append(l);
  });
  tapped.bins.forEach((_, k) => {
    const row = document.createElement('div'), text = document.createElement('span'), remove = document.createElement('button');
    row.className = 'row'; text.textContent = `Tapped bin ${k + 1} will be watched.`; remove.textContent = 'Remove';
    remove.onclick = () => { tapped.bins.splice(k, 1); render(); };
    row.append(text, remove); bc.append(row);
  });
}
function chosen() {
  const sink = (document.querySelector('input[name=sink]:checked') || {}).value;
  const binLabels = new Set([...document.querySelectorAll('input[name=bin]:checked')].map(i => i.value));
  return {
    sinkAnswer: sink,
    hand_sink: sink === 'tap' ? tapped.sink : sink === 'none' || !sink ? null : found.find(z => z.label === sink).box,
    bins: found.filter(z => binLabels.has(z.label)).map(z => z.box).concat(tapped.bins),
  };
}
function box(rect, cls, label, solid) {
  const d = document.createElement('div'), [x1, y1, x2, y2] = rect;
  d.className = `zone ${cls}` + (solid ? ' chosen' : '');
  Object.assign(d.style, {left: x1 * 100 + '%', top: y1 * 100 + '%', width: (x2 - x1) * 100 + '%', height: (y2 - y1) * 100 + '%'});
  const b = document.createElement('b'); b.textContent = label; d.append(b); return d;
}
function render() {
  choices();
  const c = chosen(), layer = $('boxes'); layer.innerHTML = '';
  for (const z of found) {
    const picked = (z.kind === 'sink' && c.sinkAnswer === z.label) || (z.kind === 'bin' && c.bins.includes(z.box));
    layer.append(box(z.box, z.kind, z.kind === 'sink' && picked ? `${z.label}: hand-wash` : z.label, picked));
  }
  if (tapped.sink) layer.append(box(tapped.sink, 'sink', 'Hand-wash sink', c.sinkAnswer === 'tap'));
  tapped.bins.forEach((r, k) => layer.append(box(r, 'bin', `Tapped bin ${k + 1}`, true)));
  const noSink = !c.hand_sink;
  $('wash-off').hidden = c.sinkAnswer !== 'none'; $('wash-on').hidden = c.sinkAnswer === 'none';
  const sinkCheck = $('check_sink_clear'), binCheck = $('check_bin_full');
  if (sinkCheck) { sinkCheck.disabled = noSink; sinkCheck.parentElement.title = noSink ? 'Needs the hand-wash sink in the picture' : ''; }
  if (binCheck) { binCheck.disabled = !c.bins.length; binCheck.parentElement.title = c.bins.length ? '' : 'Needs a bin in the picture'; }
}
function setChecks() {
  const div = $('checks');
  for (const [key, check] of Object.entries(state.checks)) {
    const l = document.createElement('label'), i = document.createElement('input');
    i.type = 'checkbox'; i.id = key; i.checked = check.on;
    l.append(i, ' ' + check.label);
    if (check.hint) { const h = document.createElement('span'); h.className = 'hint check-hint'; h.textContent = check.hint; l.append(h); }
    div.append(l);
  }
  render();
}

// Tapping: one click or touch on the picture; the server turns it into a box.
const pic = $('pic'), names = {sink: 'the hand-wash sink', bin: 'the bin'};
function startTap(kind) {
  mode = kind; pic.classList.add('tapping');
  say($('tap-hint'), `Tap ${names[kind]} in the picture.`, 'hint');
  pic.scrollIntoView({behavior: 'smooth', block: 'center'});
}
function stopTap() { mode = null; pic.classList.remove('tapping'); }
$('tap-bin').onclick = () => startTap('bin');
$('frame').addEventListener('click', async e => {
  if (!mode) return;
  const kind = mode, r = $('frame').getBoundingClientRect();
  stopTap();
  try {
    const answer = await api('/api/zones/tap', {kind, x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height});
    if (kind === 'sink') tapped.sink = answer.box; else tapped.bins.push(answer.box);
    say($('tap-hint'), 'Marked.', 'ok');
  } catch (err) { say($('tap-hint'), err.message, 'err'); }
  render();
});

// 4. Save
$('save').onclick = async () => {
  const c = chosen();
  if (!c.sinkAnswer) { say($('save-msg'), 'Answer which sink is for hand-washing (or that it is not in the picture).', 'err'); return; }
  if (c.sinkAnswer === 'tap' && !c.hand_sink) { say($('save-msg'), 'Tap the hand-wash sink in the picture first.', 'err'); return; }
  const checks = {}; for (const key of Object.keys(state.checks)) { const i = $(key); checks[key] = i.checked && !i.disabled; }
  try {
    const r = await api('/api/save', {name: $('cam-name').value, checks,
      wash_every_min: document.querySelector('input[name=wash]:checked').value || null,
      hand_sink: c.hand_sink, bins: c.bins});
    say($('save-msg'), ''); $('done').hidden = false; $('done-path').textContent = r.path; $('done-cmd').textContent = r.command;
  } catch (e) { say($('save-msg'), e.message, 'err'); }
};

loadState();
</script>
</main></body></html>
"""
