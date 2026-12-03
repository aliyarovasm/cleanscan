"""Command-line entry point.

cleanscan-edge run --source <video|rtsp> --config configs/cam.yaml --out-dir outputs/cam
cleanscan-edge demo     (every clip in samples/, then the report)
cleanscan-edge setup    (alerts and cameras, on a page in the browser)
cleanscan-edge webcam   (live test with your camera, in the browser)
cleanscan-edge report outputs/
cleanscan-edge telegram (set up alerts) / feedback (collect answers to alert buttons)
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, help="CleanScan edge worker.")


@app.callback()
def _root() -> None:
    """CleanScan edge worker."""
    _quiet_library_logs()


def _quiet_library_logs() -> None:
    """Hide harmless library warnings and progress bars that would read like errors in the output.

    Runs before any command imports torch or transformers, which read these settings on import.
    """
    import logging
    import os

    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    # "Redirects are currently not supported in Windows or MacOs": about torch.distributed, unused here.
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").addFilter(lambda _: False)


@app.command()
def run(
    source: Annotated[
        str | None, typer.Option(help="Video file path or rtsp:// URL (default: the config's source).")
    ] = None,
    out_dir: Annotated[
        Path | None, typer.Option(help="Folder for alert photos and the report (default outputs/<name>).")
    ] = None,
    config: Annotated[Path | None, typer.Option(help="Camera config YAML with zones and rules.")] = None,
    fps: Annotated[float, typer.Option(help="Frames per second to analyse.")] = 5.0,
    threshold: Annotated[
        float, typer.Option(help="Lowest detection confidence passed to the tracker (new people need 0.5).")
    ] = 0.25,
    max_frames: Annotated[int | None, typer.Option(help="Stop after N sampled frames.")] = None,
    device: Annotated[str | None, typer.Option(help="cuda, mps or cpu (auto if omitted).")] = None,
    save_video: Annotated[
        bool, typer.Option("--save-video", help="Also save the analysed video with boxes and alerts drawn.")
    ] = False,
) -> None:
    """Detect people, apply hygiene rules and save the results."""
    from cleanscan_edge.config import CameraConfig, load_config, with_default_prep
    from cleanscan_edge.detectors.rtdetr import RTDetrDetector
    from cleanscan_edge.ingest import FrameSource
    from cleanscan_edge.pipeline import run as run_pipeline
    from cleanscan_edge.report import build_report

    cam = load_config(config) if config else None
    source = source or (cam.source if cam else None)
    if source is None:
        raise typer.Exit("Give --source, or a --config that has a source (as `cleanscan-edge setup` writes).")
    cam = cam or CameraConfig(name=Path(source).stem, zones=with_default_prep([]))
    out_dir = out_dir or Path("outputs") / (config.stem if config else Path(source).stem)
    detector = RTDetrDetector(threshold=threshold, classes={"person"}, device=device)
    checks = _ModelChecks(device).for_camera(cam)
    notifier = _notifier()
    typer.echo(f"\n{cam.name}: {source} (models on {detector.device})")
    stats = run_pipeline(
        FrameSource(source, sample_fps=fps, max_frames=max_frames),
        detector,
        out_dir,
        cam,
        checks,
        notifier,
        save_video=save_video,
    )
    _echo_stats(stats)
    if save_video:
        typer.echo(f"Video: {out_dir / 'annotated.mp4'}")
    path = build_report([out_dir], out_dir / "report.html")
    typer.echo(f"Report: {path}")
    _close(notifier, [out_dir], path)


@app.command()
def setup(
    port: Annotated[int, typer.Option(help="Local port for the setup page.")] = 8766,
    env_file: Annotated[Path, typer.Option(help="Where to save the Telegram settings.")] = Path(".env"),
    cameras_dir: Annotated[Path, typer.Option(help="Where to save camera configs.")] = Path("cameras"),
    find_zones: Annotated[
        bool, typer.Option("--find-zones/--no-find-zones", help="Look for sinks and bins with OWLv2.")
    ] = True,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the page automatically.")
    ] = True,
) -> None:
    """Set up Telegram alerts and cameras on a page in your browser, without editing files."""
    import signal
    import webbrowser

    from cleanscan_edge.setup_wizard import Wizard, make_server

    signal.signal(signal.SIGINT, signal.default_int_handler)
    wizard = Wizard(env_file, cameras_dir, **({} if find_zones else {"zone_finder": None}))
    server = make_server(wizard, port)
    url = f"http://127.0.0.1:{port}"
    typer.echo(f"Open {url} in your browser. Ctrl+C here when you are done.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


@app.command()
def webcam(
    config: Annotated[Path, typer.Option(help="Camera config YAML with zones and rules.")] = Path(
        "configs/webcam.yaml"
    ),
    out_dir: Annotated[Path | None, typer.Option(help="Folder for alert photos and the report.")] = None,
    port: Annotated[int, typer.Option(help="Local port for the browser page.")] = 8765,
    open_browser: Annotated[
        bool, typer.Option("--open/--no-open", help="Open the page automatically.")
    ] = True,
    device: Annotated[str | None, typer.Option(help="cuda, mps or cpu (auto if omitted).")] = None,
) -> None:
    """Live test with your camera through the browser (no terminal camera permission needed)."""
    import signal
    import threading
    import webbrowser

    from cleanscan_edge.browser_cam import BrowserSource, LiveView, make_server
    from cleanscan_edge.config import load_config
    from cleanscan_edge.detectors.rtdetr import RTDetrDetector
    from cleanscan_edge.pipeline import run as run_pipeline
    from cleanscan_edge.report import build_report
    from cleanscan_edge.rules import BoardMemory

    cam = load_config(config)
    out_dir = out_dir or Path("outputs") / config.stem
    boards = BoardMemory(out_dir / "board_colours.json")
    detector = RTDetrDetector(threshold=0.25, classes={"person"}, device=device)
    checks = _ModelChecks(device).for_camera(cam)
    notifier = _notifier()
    # Make Ctrl+C always stop the run, even if the parent shell started it with SIGINT ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    source, view = BrowserSource(), LiveView(cam.zones, boards)
    server = make_server(source, view, cam.name, port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    typer.echo(f"\n{cam.name} (models on {detector.device})")
    typer.echo(f"Open {url} in Chrome or Safari, click Start camera and allow it. Ctrl+C here to stop.")
    if open_browser:
        webbrowser.open(url)
    try:
        stats = run_pipeline(
            source,
            detector,
            out_dir,
            cam,
            checks,
            notifier,
            view.on_frame,
            view.zone_updates,
            boards,
        )
    finally:
        source.stopped.set()
        server.shutdown()
    _echo_stats(stats)
    path = build_report([out_dir], out_dir / "report.html")
    typer.echo(f"Report: {path}")
    _close(notifier, [out_dir], path)


@app.command()
def demo(
    samples: Annotated[Path, typer.Option(help="Folder of demo clips.")] = Path("samples"),
    configs: Annotated[Path, typer.Option(help="Folder of <clip>.yaml camera configs.")] = Path("configs"),
    outputs: Annotated[Path, typer.Option(help="Where to write results.")] = Path("outputs"),
    device: Annotated[str | None, typer.Option(help="cuda, mps or cpu (auto if omitted).")] = None,
    save_video: Annotated[
        bool, typer.Option(help="Save each clip's video with boxes and alerts drawn (stock clips, so on).")
    ] = True,
) -> None:
    """Analyse every clip in `samples/` (models loaded once), then build the HTML report."""
    from cleanscan_edge.config import CameraConfig, load_config, with_default_prep
    from cleanscan_edge.detectors.rtdetr import RTDetrDetector
    from cleanscan_edge.ingest import FrameSource
    from cleanscan_edge.pipeline import run as run_pipeline
    from cleanscan_edge.report import build_report

    clips = sorted(samples.glob("*.mp4"))
    if not clips:
        raise typer.Exit("No clips found. Run `make samples` first.")
    detector = RTDetrDetector(threshold=0.25, classes={"person"}, device=device)
    models = _ModelChecks(device)
    notifier = _notifier()
    dirs = [outputs / clip.stem for clip in clips]
    for clip, out_dir in zip(clips, dirs, strict=True):
        cfg_path = configs / f"{clip.stem}.yaml"
        cam = (
            load_config(cfg_path)
            if cfg_path.exists()
            else CameraConfig(name=clip.stem, zones=with_default_prep([]))
        )
        checks = models.for_camera(cam)
        typer.echo(f"\n{cam.name}: {clip} (models on {detector.device})")
        stats = run_pipeline(
            FrameSource(str(clip)), detector, out_dir, cam, checks, notifier, save_video=save_video
        )
        _echo_stats(stats)
    path = build_report(dirs, outputs / "report.html")
    typer.echo(f"Report: {path}")
    _close(notifier, dirs, path)


class _ModelChecks:
    """Loads the shared image-text model and each check only when a camera enables it."""

    def __init__(self, device: str | None) -> None:
        self.device = device
        self._model = None
        self._head = self._gloves = self._zones = self._boards = self._poses = None

    def model(self):
        if self._model is None:
            from cleanscan_edge.detectors.zero_shot import ZeroShotModel

            self._model = ZeroShotModel(device=self.device)
        return self._model

    def for_camera(self, cam):
        """Checks for one camera, with per-camera history cleared."""
        from cleanscan_edge.pipeline import Checks

        rules = cam.rules
        checks = Checks()
        if rules.check_head_covering:
            from cleanscan_edge.detectors.person_checks import HeadCoverClassifier

            self._head = self._head or HeadCoverClassifier(model=self.model())
            checks.head = self._head
        if rules.check_gloves:
            from cleanscan_edge.detectors.person_checks import GloveClassifier

            self._gloves = self._gloves or GloveClassifier(self.model())
            checks.gloves = self._gloves
        if rules.check_sink_clear or rules.check_bin_full:
            from cleanscan_edge.detectors.zone_state import ZoneStateChecker

            self._zones = self._zones or ZoneStateChecker(self.model())
            checks.zones = self._zones
        if rules.check_boards:
            from cleanscan_edge.detectors.boards import BoardChecker

            self._boards = self._boards or BoardChecker(self.model())
            checks.boards = self._boards
        if cam.blur_faces:
            from cleanscan_edge.detectors.pose import PoseEstimator

            self._poses = self._poses or PoseEstimator(device=self.device)
            checks.poses = self._poses
        for check in (checks.head, checks.gloves, checks.zones, checks.boards):
            if check is not None:
                check.reset()
        return checks


def _notifier():
    from cleanscan_edge.notify import TelegramNotifier

    notifier = TelegramNotifier.from_env()
    typer.echo("Telegram alerts: " + ("on" if notifier else "off (see `cleanscan-edge telegram --help`)"))
    return notifier


def _close(notifier, dirs: list[Path], report_path: Path | None = None) -> None:
    """Send the run summary (and report) to Telegram, then wait for everything to be delivered."""
    if notifier is None:
        return
    from cleanscan_edge.report import summary_text

    done = [d for d in dirs if (d / "summary.json").exists()]
    if done:
        text = summary_text(done) + ("\nThe full report is attached." if report_path else "")
        notifier.send_message(text)
    if report_path is not None:
        notifier.send_document(report_path.read_bytes(), "cleanscan-report.html", "CleanScan hygiene report")
    typer.echo("Sending queued Telegram messages ...")
    notifier.close()
    typer.echo(f"Telegram: {notifier.sent} sent, {notifier.failed} failed")


def _echo_stats(stats) -> None:
    typer.echo(
        f"  done: {stats.frames} frames at {stats.fps:.1f} fps, {stats.people} people, "
        f"{stats.hand_washes} hand-washes, {sum(stats.alerts.values())} alerts"
    )


@app.command()
def report(
    outputs: Annotated[Path, typer.Argument(help="Folder containing one sub-folder per camera.")],
    out: Annotated[Path | None, typer.Option(help="HTML file to write.")] = None,
) -> None:
    """Combine camera results into one HTML report."""
    from cleanscan_edge.report import build_report

    if not outputs.is_dir():
        raise typer.Exit(f"No such folder: {outputs}")
    dirs = sorted(p for p in outputs.iterdir() if (p / "summary.json").exists())
    path = build_report(dirs, out or outputs / "report.html")
    typer.echo(f"Report: {path}")


@app.command()
def feedback(
    outputs: Annotated[Path, typer.Argument(help="Folder containing one sub-folder per camera.")] = Path(
        "outputs"
    ),
    minutes: Annotated[float, typer.Option(help="How long to wait for new button presses.")] = 2.0,
) -> None:
    """Collect "Resolved" / "False alarm" presses on Telegram alerts sent by earlier runs.

    Telegram keeps presses for 24 hours. Answers go to <camera>/feedback.jsonl
    and appear in the report the next time it is built.
    """
    import time

    from cleanscan_edge.alerts import record_feedback
    from cleanscan_edge.notify import TelegramNotifier

    notifier = TelegramNotifier.from_env()
    if notifier is None:
        raise typer.Exit("Telegram is not set up. See `cleanscan-edge telegram --help`.")
    if not outputs.is_dir():
        raise typer.Exit(f"No such folder: {outputs}")
    dirs = sorted(p for p in outputs.iterdir() if (p / "events.jsonl").exists())
    saved = []

    def handle(alert_id: str, verdict: str, user: str) -> bool:
        for d in dirs:
            if record := record_feedback(d, alert_id, verdict, user):
                saved.append(record)
                typer.echo(f"  {user}: {d.name}/{record['snapshot']} is {verdict.replace('_', ' ')}")
                return True
        return False

    notifier.on_feedback("", handle)
    typer.echo(f"Collecting answers for {minutes:g} min (Ctrl+C to stop) ...")
    try:
        time.sleep(minutes * 60)
    except KeyboardInterrupt:
        pass
    notifier.close()
    typer.echo(f"{len(saved)} answer(s) saved. Rebuild the report with `cleanscan-edge report {outputs}`.")


@app.command()
def telegram(
    test: Annotated[bool, typer.Option(help="Send a test message to TELEGRAM_CHAT_ID.")] = False,
) -> None:
    """Set up Telegram alerts.

    1. In Telegram, message @BotFather, send /newbot and copy the token.
    2. Put TELEGRAM_BOT_TOKEN=<token> in a .env file in the repo root.
    3. Send any message to your new bot, then run this command to find your chat ID.
    4. Add TELEGRAM_CHAT_ID=<id> to .env and run with --test.
    """
    import os

    from cleanscan_edge.notify import TelegramNotifier, load_dotenv, recent_chats

    load_dotenv()
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise typer.Exit("TELEGRAM_BOT_TOKEN is not set. See `cleanscan-edge telegram --help`.")
    if not test:
        chats = recent_chats(token)
        if not chats:
            typer.echo("No chats yet. Send any message to your bot in Telegram, then run this again.")
        for chat_id, name in chats.items():
            typer.echo(f"TELEGRAM_CHAT_ID={chat_id}   ({name})")
        return
    notifier = TelegramNotifier.from_env()
    if notifier is None:
        raise typer.Exit("TELEGRAM_CHAT_ID is not set. Run `cleanscan-edge telegram` to find it.")
    notifier.send_message("✅ CleanScan is connected. Hygiene alerts will arrive in this chat.")
    notifier.close()
    typer.echo("Test message sent." if notifier.sent else "Sending failed: check the token and chat ID.")
