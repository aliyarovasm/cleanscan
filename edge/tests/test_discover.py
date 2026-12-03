"""Camera discovery against a fake ONVIF camera on localhost. No real network is probed."""

from __future__ import annotations

import base64
import hashlib
import re
import socket
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from cleanscan_edge.discover import (
    WrongPassword,
    connect,
    hide_password,
    parse_probe_matches,
    pick_profile,
    with_credentials,
    ws_discover,
)

PROBE_MATCH = b"""<?xml version="1.0" encoding="UTF-8"?>
<SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery">
 <SOAP-ENV:Body><d:ProbeMatches><d:ProbeMatch>
  <d:Types>dn:NetworkVideoTransmitter</d:Types>
  <d:Scopes>onvif://www.onvif.org/type/video_encoder onvif://www.onvif.org/name/Kitchen_Cam
   onvif://www.onvif.org/hardware/DS-2CD1023 onvif://www.onvif.org/location/</d:Scopes>
  <d:XAddrs>http://192.168.1.64/onvif/device_service http://[fe80::1]/onvif/device_service</d:XAddrs>
 </d:ProbeMatch></d:ProbeMatches></SOAP-ENV:Body>
</SOAP-ENV:Envelope>"""

USER, PASSWORD = "admin", "s3cret&pass"
CAMERA_CLOCK_AHEAD = timedelta(hours=3)  # cheap cameras are often hours off


def test_probe_match_gives_address_name_and_model():
    (cam,) = parse_probe_matches(PROBE_MATCH)
    assert cam.address == "http://192.168.1.64/onvif/device_service"
    assert cam.host == "192.168.1.64"
    assert cam.name == "Kitchen Cam"
    assert cam.hardware == "DS-2CD1023"
    assert parse_probe_matches(b"not xml") == []


def test_discovery_probe_collects_answers():
    """A local UDP responder stands in for the multicast group."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    probes = []

    def answer():
        data, sender = server.recvfrom(65535)
        probes.append(data)
        server.sendto(PROBE_MATCH, sender)
        server.sendto(PROBE_MATCH, sender)  # cameras often answer twice

    threading.Thread(target=answer, daemon=True).start()
    cameras = ws_discover(timeout_s=1.0, target=server.getsockname())
    server.close()
    assert b"NetworkVideoTransmitter" in probes[0]
    assert [c.host for c in cameras] == ["192.168.1.64"]


def _field(body: str, name: str) -> str:
    match = re.search(rf"<(?:\w+:)?{name}[^>]*>([^<]*)</", body)
    return match.group(1) if match else ""


class FakeCamera(BaseHTTPRequestHandler):
    """Follows the ONVIF device and media services just far enough for CleanScan."""

    def log_message(self, *args):
        pass

    def _reply(self, code: int, inner: str) -> None:
        body = (
            '<?xml version="1.0"?><s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope" '
            'xmlns:tt="http://www.onvif.org/ver10/schema" xmlns:trt="http://www.onvif.org/ver10/media/wsdl" '
            f'xmlns:tds="http://www.onvif.org/ver10/device/wsdl"><s:Body>{inner}</s:Body></s:Envelope>'
        ).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/soap+xml")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _signed_correctly(self, body: str) -> bool:
        created = _field(body, "Created")
        nonce = base64.b64decode(_field(body, "Nonce") or "")
        expected = base64.b64encode(hashlib.sha1(nonce + created.encode() + PASSWORD.encode()).digest())
        if _field(body, "Username") != USER or _field(body, "Password") != expected.decode():
            return False
        sent = datetime.strptime(created, "%Y-%m-%dT%H:%M:%S.000Z").replace(tzinfo=UTC)
        return abs(sent - (datetime.now(UTC) + CAMERA_CLOCK_AHEAD)) < timedelta(seconds=5)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"])).decode()
        port = self.server.server_address[1]
        if "GetSystemDateAndTime" in body:
            now = datetime.now(UTC) + CAMERA_CLOCK_AHEAD
            parts = "".join(
                f"<tt:{k}>{v}</tt:{k}>"
                for k, v in (("Year", now.year), ("Month", now.month), ("Day", now.day))
            )
            time_parts = "".join(
                f"<tt:{k}>{v}</tt:{k}>"
                for k, v in (("Hour", now.hour), ("Minute", now.minute), ("Second", now.second))
            )
            self._reply(
                200,
                "<tds:GetSystemDateAndTimeResponse><tds:SystemDateAndTime><tt:UTCDateTime>"
                f"<tt:Date>{parts}</tt:Date><tt:Time>{time_parts}</tt:Time>"
                "</tt:UTCDateTime></tds:SystemDateAndTime></tds:GetSystemDateAndTimeResponse>",
            )
            return
        if not self._signed_correctly(body):
            self._reply(
                400,
                "<s:Fault><s:Code><s:Subcode><s:Value>ter:NotAuthorized</s:Value></s:Subcode></s:Code></s:Fault>",
            )
            return
        if "GetCapabilities" in body:
            self._reply(
                200,
                "<tds:GetCapabilitiesResponse><tds:Capabilities><tt:Media>"
                f"<tt:XAddr>http://127.0.0.1:{port}/onvif/media</tt:XAddr>"
                "</tt:Media></tds:Capabilities></tds:GetCapabilitiesResponse>",
            )
        elif "GetProfiles" in body and self.path == "/onvif/media":
            profiles = "".join(
                f'<trt:Profiles token="{token}"><tt:VideoEncoderConfiguration><tt:Resolution>'
                f"<tt:Width>{width}</tt:Width><tt:Height>{width * 9 // 16}</tt:Height>"
                "</tt:Resolution></tt:VideoEncoderConfiguration></trt:Profiles>"
                for token, width in (("main", 3840), ("sub", 1280), ("third", 352))
            )
            self._reply(200, f"<trt:GetProfilesResponse>{profiles}</trt:GetProfilesResponse>")
        elif "GetStreamUri" in body and self.path == "/onvif/media":
            token = _field(body, "ProfileToken")
            self._reply(
                200,
                "<trt:GetStreamUriResponse><trt:MediaUri>"
                f"<tt:Uri>rtsp://127.0.0.1:554/live/{token}</tt:Uri>"
                "</trt:MediaUri></trt:GetStreamUriResponse>",
            )
        else:
            self._reply(400, "<s:Fault/>")


@pytest.fixture
def camera():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeCamera)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/onvif/device_service"
    server.shutdown()
    server.server_close()


def test_onvif_gives_the_stream_address_with_credentials(camera):
    grabbed = []

    def grab(uri, timeout):
        grabbed.append(uri)
        return np.zeros((4, 4, 3), np.uint8)

    conn = connect(camera, USER, PASSWORD, grab=grab)
    assert conn.how == "onvif"
    # The 1280-wide profile, not 4K; the password is URL-encoded into the address.
    assert conn.uri == "rtsp://admin:s3cret%26pass@127.0.0.1:554/live/sub"
    assert grabbed == [conn.uri]
    assert hide_password(conn.uri) == "rtsp://admin:***@127.0.0.1:554/live/sub"


def test_wrong_password_is_reported(camera):
    with pytest.raises(WrongPassword):
        connect(camera, USER, "wrong", grab=lambda uri, t: np.zeros((4, 4, 3), np.uint8))


def test_camera_without_onvif_is_tried_on_brand_paths():
    """Nothing listens on port 1, so ONVIF fails and the usual rtsp paths are tried in order."""
    tried = []

    def grab(uri, timeout):
        tried.append(uri)
        return np.zeros((4, 4, 3), np.uint8) if uri.endswith("subtype=1") else None

    conn = connect("127.0.0.1:1", "admin", "pw", timeout_s=1.0, grab=grab)
    assert conn.how == "rtsp path"
    assert tried[0] == "rtsp://admin:pw@127.0.0.1:554/Streaming/Channels/102"
    assert conn.uri == "rtsp://admin:pw@127.0.0.1:554/cam/realmonitor?channel=1&subtype=1"


def test_nothing_answers_gives_advice():
    with pytest.raises(ValueError, match="same network"):
        connect("127.0.0.1:1", timeout_s=1.0, grab=lambda uri, t: None)


def test_video_file_and_rtsp_address_are_used_as_given(tmp_path):
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"")
    frame = np.zeros((4, 4, 3), np.uint8)
    assert connect(str(clip), grab=lambda uri, t: frame).how == "file"
    conn = connect("rtsp://10.0.0.5/stream1", "u", "p", grab=lambda uri, t: frame)
    assert conn.uri == "rtsp://u:p@10.0.0.5/stream1"
    with pytest.raises(ValueError, match="No such file"):
        connect(str(tmp_path / "missing.mp4"), grab=lambda uri, t: frame)


def test_helpers():
    assert pick_profile([("a", 3840), ("b", 1920), ("c", 640)]) == "b"
    assert pick_profile([("only", 0)]) == "only"
    assert with_credentials("rtsp://x:y@h/p", "u", "p") == "rtsp://x:y@h/p"
    assert with_credentials("rtsp://h:8554/p", "", "") == "rtsp://h:8554/p"
    assert hide_password("rtsp://h/p") == "rtsp://h/p"
