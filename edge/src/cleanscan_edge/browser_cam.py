"""Live test through the browser's camera: `cleanscan-edge webcam`.

On macOS a Python process started from a terminal often cannot open the
camera (the permission belongs to the terminal app and is easy to get wrong).
Browsers handle camera permission well, so here the browser captures the
camera, posts ~5 JPEG frames per second to a local server, and shows the
annotated result next to the raw view. Nothing leaves the machine: the server
listens on 127.0.0.1 only.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from cleanscan_edge.rules import BoardMemory
from cleanscan_edge.types import Event, Frame
from cleanscan_edge.zones import Zone

MAX_UPLOAD = 5_000_000
# Zones drawn in the page get these names; drawing one again replaces it.
DRAWN_ZONE_NAMES = {"sink": "my sink", "bin": "my bin", "prep": "my prep area", "board": "my board"}


class BrowserSource:
    """Frame source fed by the HTTP server; quacks like FrameSource for the pipeline."""

    uri = "browser camera"
    is_live = True

    def __init__(self, sample_fps: float = 5.0) -> None:
        self.sample_fps = sample_fps
        self.effective_fps = sample_fps
        self._frames: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._started: float | None = None
        self.stopped = threading.Event()
        self.index = 0

    def put(self, image: np.ndarray) -> None:
        """Queue the newest frame; an older frame not yet analysed is dropped."""
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass
        self._frames.put_nowait(image)

    def __iter__(self) -> Iterator[Frame]:
        while not self.stopped.is_set():
            try:
                image = self._frames.get(timeout=0.5)  # short timeout keeps Ctrl+C responsive
            except queue.Empty:
                continue
            now = time.monotonic()
            self._started = self._started or now
            yield Frame(index=self.index, timestamp_s=now - self._started, image=image)
            self.index += 1


class LiveView:
    """Latest annotated frame, status line, recent alerts and drawn zones, shared with the HTTP handlers."""

    def __init__(self, zones: list[Zone] | None = None, boards: BoardMemory | None = None) -> None:
        self.lock = threading.Lock()
        self.boards = boards
        self.initial_zones = list(zones or [])
        self.zones = list(self.initial_zones)
        self._zones_changed = False
        self.jpeg: bytes | None = None
        self.status = "waiting for the first frame ..."
        self.alerts: list[str] = []
        self.version = 0
        self.updated = threading.Condition(self.lock)

    def on_frame(self, image: np.ndarray, status: str, events: list[Event]) -> None:
        ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.lock:
            if ok:
                self.jpeg = jpeg.tobytes()
            self.status = status
            for e in events:
                who = f"person #{e.track_id}" if e.track_id is not None else e.zone
                icon = "🚨" if e.severity == "violation" else ("📌" if e.type == "board_assigned" else "✅")
                self.alerts.insert(0, f"{time.strftime('%H:%M:%S')} {icon} {e.message} ({who})")
            del self.alerts[20:]
            self.version += 1
            self.updated.notify_all()

    def draw_zone(self, kind: str, rect: list[float]) -> None:
        """Add a rectangular zone (normalised x1, y1, x2, y2), replacing an earlier one of that kind.

        Drawing a prep area replaces the config's prep zones, e.g. the default "whole view".
        """
        x1, y1, x2, y2 = (min(1.0, max(0.0, float(v))) for v in rect)
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 < 0.03 or y2 - y1 < 0.03:
            raise ValueError("zone too small")
        zone = Zone(DRAWN_ZONE_NAMES[kind], kind, ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
        with self.lock:
            self.zones = [z for z in self.zones if z.kind != kind and z.name != zone.name] + [zone]
            self._zones_changed = True

    def reset_zones(self) -> None:
        with self.lock:
            self.zones = list(self.initial_zones)
            self._zones_changed = True

    def forget_boards(self) -> None:
        """Forget what each board colour is for; the next use of each colour is learned again."""
        if self.boards is not None:
            self.boards.forget()

    def zone_updates(self) -> list[Zone] | None:
        """Called by the pipeline each frame: the new zone list if it changed, else None."""
        with self.lock:
            if not self._zones_changed:
                return None
            self._zones_changed = False
            return list(self.zones)


def make_server(source: BrowserSource, view: LiveView, camera: str, port: int = 8765) -> ThreadingHTTPServer:
    page = PAGE.replace("{{camera}}", camera).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:  # keep the terminal for alerts
            pass

        def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (http.server name)
            if self.path == "/":
                self._send(page, "text/html; charset=utf-8")
            elif self.path.startswith("/latest.jpg") and view.jpeg is not None:
                with view.lock:
                    body = view.jpeg
                self._send(body, "image/jpeg")
            elif self.path == "/status":
                with view.lock:
                    zones = [{"name": z.name, "kind": z.kind} for z in view.zones]
                    body = json.dumps(
                        {
                            "status": view.status,
                            "alerts": view.alerts,
                            "version": view.version,
                            "zones": zones,
                        }
                    )
                self._send(body.encode(), "application/json")
            else:
                self._send(b"not found", "text/plain", 404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", 0))
            if self.path == "/zones" and 0 < length <= 10_000:
                try:
                    req = json.loads(self.rfile.read(length))
                    if req.get("reset"):
                        view.reset_zones()
                    elif req.get("forget_boards"):
                        view.forget_boards()
                    elif req.get("kind") in DRAWN_ZONE_NAMES:
                        view.draw_zone(req["kind"], req["rect"])
                    else:
                        raise ValueError("unknown zone kind")
                except (ValueError, KeyError, TypeError) as e:
                    self._send(str(e).encode(), "text/plain", 400)
                    return
                self._send(b"ok", "text/plain")
                return
            if self.path != "/frame" or not 0 < length <= MAX_UPLOAD:
                self._send(b"bad request", "text/plain", 400)
                return
            image = cv2.imdecode(np.frombuffer(self.rfile.read(length), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                self._send(b"not a JPEG", "text/plain", 400)
                return
            with view.lock:
                seen = view.version
            source.put(image)
            with view.lock:  # wait for the analysis so the browser paces itself to the model's speed
                view.updated.wait_for(lambda: view.version > seen, timeout=10)
            self._send(b"ok", "text/plain")

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CleanScan live test</title>
<style>
  :root { --ink:#1f2a44; --muted:#5b6478; --bg:#f6f8f7; --card:#fff; --line:#e3e7ea; --red:#c8323b; }
  body { margin:0; font:15px/1.45 -apple-system, system-ui, sans-serif; color:var(--ink); background:var(--bg); }
  main { max-width:1200px; margin:0 auto; padding:16px; }
  h1 { font-size:20px; margin:0 0 4px; } .sub { color:var(--muted); margin:0 0 12px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
  @media (max-width:800px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px; }
  .card h2 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:0 0 8px; }
  video, img { width:100%; border-radius:6px; background:#000; display:block; min-height:120px; }
  .draw { position:relative; } .draw img { user-select:none; -webkit-user-drag:none; }
  .draw.on img { cursor:crosshair; outline:3px solid #2f6fdb; }
  #box { position:absolute; border:2px dashed #2f6fdb; background:rgba(47,111,219,.15); display:none; pointer-events:none; }
  .tools { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:0 0 12px; }
  button.active { background:#2f6fdb; color:#fff; border-color:#2f6fdb; }
  .hint { color:var(--muted); font-size:13px; }
  #status { font-family:ui-monospace, Menlo, monospace; font-size:13px; white-space:pre-wrap; }
  #alerts { margin:0; padding-left:18px; } #alerts li { margin:2px 0; }
  button { font:inherit; padding:8px 14px; border-radius:8px; border:1px solid var(--line); background:#fff; cursor:pointer; }
  .err { color:var(--red); }
</style></head><body><main>
<h1>CleanScan live test · {{camera}}</h1>
<p class="sub">Your browser sends the camera picture to CleanScan on this computer only (127.0.0.1). Faces are pixelated in the analysed view. Stop with Ctrl+C in the terminal.</p>
<p><button id="start">Start camera</button> <select id="cams"></select> <span id="msg"></span></p>
<p class="hint" style="margin:0 0 8px"><b>Holding the camera?</b> Just point it at a sink, bin or cutting board for a few seconds: CleanScan finds it in the picture. <b>Fixed camera?</b> Mark them so only that area is checked.</p>
<p class="hint" style="margin:0 0 8px"><b>Cutting boards:</b> the first time a board colour is used, CleanScan remembers the food (e.g. red = raw meat). Using that board later for food on the other side of raw / ready-to-eat raises a cross-contamination alert.</p>
<div class="tools">
  <b>Mark on the picture (optional):</b>
  <button data-kind="sink">Sink</button><button data-kind="bin">Bin</button><button data-kind="board">Board</button><button data-kind="prep">Prep area</button>
  <button id="reset">Reset zones</button> <button id="forget">Forget boards</button>
  <span class="hint" id="hint">Click a button, then drag a box around it on the right-hand picture.</span>
</div>
<div class="grid">
  <div class="card"><h2>Camera</h2><video id="video" autoplay playsinline muted></video></div>
  <div class="card"><h2>CleanScan sees</h2><div class="draw" id="draw"><img id="out" alt="Analysed frame"><div id="box"></div></div></div>
</div>
<div class="grid" style="margin-top:12px">
  <div class="card"><h2>Live state</h2><div id="status">not started</div></div>
  <div class="card"><h2>Alerts</h2><ol id="alerts"><li>none yet</li></ol></div>
</div>
<canvas id="canvas" hidden></canvas>
<script>
const video = document.getElementById('video'), canvas = document.getElementById('canvas');
const out = document.getElementById('out'), msg = document.getElementById('msg'), cams = document.getElementById('cams');
let running = false;

async function listCams() {
  const devices = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput');
  cams.innerHTML = devices.map((d, i) => `<option value="${d.deviceId}">${d.label || 'Camera ' + (i + 1)}</option>`).join('');
}

async function start() {
  try {
    const id = cams.value;
    const stream = await navigator.mediaDevices.getUserMedia({
      video: id ? {deviceId: {exact: id}, width: 1280, height: 720} : {width: 1280, height: 720}, audio: false});
    if (video.srcObject) video.srcObject.getTracks().forEach(t => t.stop());
    video.srcObject = stream;
    await video.play();
    await listCams();
    msg.textContent = 'running'; msg.className = '';
    if (!running) { running = true; loop(); }
  } catch (e) {
    msg.textContent = 'Camera blocked: ' + e.message + '. Allow the camera for this page (address bar icon) and in macOS System Settings > Privacy & Security > Camera for your browser.';
    msg.className = 'err';
  }
}

async function loop() {
  while (running) {
    const t0 = performance.now();
    if (video.videoWidth) {
      canvas.width = video.videoWidth; canvas.height = video.videoHeight;
      canvas.getContext('2d').drawImage(video, 0, 0);
      const blob = await new Promise(r => canvas.toBlob(r, 'image/jpeg', 0.85));
      try {
        await fetch('/frame', {method: 'POST', body: blob});
        out.src = '/latest.jpg?' + Date.now();
        const s = await (await fetch('/status')).json();
        document.getElementById('status').textContent = s.status.split(', ').join('\\n');
        document.getElementById('alerts').innerHTML = s.alerts.length
          ? s.alerts.map(a => `<li>${a.replace(/</g, '&lt;')}</li>`).join('') : '<li>none yet</li>';
      } catch (e) { msg.textContent = 'CleanScan stopped (terminal closed?)'; msg.className = 'err'; running = false; }
    }
    await new Promise(r => setTimeout(r, Math.max(0, 200 - (performance.now() - t0))));  // ~5 fps
  }
}

// Drawing zones: drag a rectangle on the analysed picture, then send it as fractions of the frame.
const draw = document.getElementById('draw'), box = document.getElementById('box'), hint = document.getElementById('hint');
let kind = null, from = null;
document.querySelectorAll('button[data-kind]').forEach(b => b.onclick = () => {
  kind = kind === b.dataset.kind ? null : b.dataset.kind;
  document.querySelectorAll('button[data-kind]').forEach(x => x.classList.toggle('active', x.dataset.kind === kind));
  draw.classList.toggle('on', !!kind);
  hint.textContent = kind ? `Drag a box around the ${kind === 'prep' ? 'prep area' : kind} on the right-hand picture.`
                          : 'Click a button, then drag a box around it on the right-hand picture.';
});
function frac(e) {
  const r = out.getBoundingClientRect();
  return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
}
out.addEventListener('mousedown', e => { if (!kind || !out.naturalWidth) return; e.preventDefault(); from = frac(e); });
window.addEventListener('mousemove', e => {
  if (!from) return;
  const to = frac(e), r = out.getBoundingClientRect();
  Object.assign(box.style, {display: 'block',
    left: Math.min(from[0], to[0]) * r.width + 'px', top: Math.min(from[1], to[1]) * r.height + 'px',
    width: Math.abs(to[0] - from[0]) * r.width + 'px', height: Math.abs(to[1] - from[1]) * r.height + 'px'});
});
window.addEventListener('mouseup', async e => {
  if (!from) return;
  const to = frac(e), rect = [from[0], from[1], to[0], to[1]];
  from = null; box.style.display = 'none';
  const res = await fetch('/zones', {method: 'POST', body: JSON.stringify({kind, rect})});
  hint.textContent = res.ok ? `${kind === 'prep' ? 'Prep area' : kind[0].toUpperCase() + kind.slice(1)} marked. Step out of view so CleanScan can check it.`
                            : 'Box too small, try again.';
  if (res.ok) document.querySelector(`button[data-kind="${kind}"]`).click();
});
document.getElementById('reset').onclick = async () => {
  await fetch('/zones', {method: 'POST', body: JSON.stringify({reset: true})});
  hint.textContent = 'Zones reset to the camera config.';
};
document.getElementById('forget').onclick = async () => {
  await fetch('/zones', {method: 'POST', body: JSON.stringify({forget_boards: true})});
  hint.textContent = 'Board colours forgotten: the next use of each colour is learned again.';
};

document.getElementById('start').onclick = start;
cams.onchange = start;
listCams();
</script>
</main></body></html>
"""
