"""Find IP cameras on the kitchen's network and work out their video addresses.

Most IP cameras speak ONVIF, an industry standard. Two parts of it are used here:

1. WS-Discovery: one UDP "probe" message to a multicast address, and every
   camera on the local network answers with its ONVIF address and name.
   No password is needed for this.
2. GetStreamUri: with the camera's user name and password, ask the camera for
   its rtsp:// video address. This replaces looking it up in the manual.

Cameras without ONVIF are tried with the rtsp:// paths that the common brands
use. Only standard-library networking is used. edge/tests/test_discover.py runs
the whole exchange against a simulated ONVIF camera.
"""

from __future__ import annotations

import base64
import hashlib
import os
import socket
import time
import urllib.error
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from urllib.parse import quote, unquote, urlsplit, urlunsplit

import cv2
import numpy as np

MULTICAST = ("239.255.255.250", 3702)

PROBE = """<?xml version="1.0" encoding="UTF-8"?>
<e:Envelope xmlns:e="http://www.w3.org/2003/05/soap-envelope"
 xmlns:w="http://schemas.xmlsoap.org/ws/2004/08/addressing"
 xmlns:d="http://schemas.xmlsoap.org/ws/2005/04/discovery"
 xmlns:dn="http://www.onvif.org/ver10/network/wsdl">
 <e:Header>
  <w:MessageID>uuid:{id}</w:MessageID>
  <w:To e:mustUnderstand="true">urn:schemas-xmlsoap-org:ws:2005:04:discovery</w:To>
  <w:Action e:mustUnderstand="true">http://schemas.xmlsoap.org/ws/2005/04/discovery/Probe</w:Action>
 </e:Header>
 <e:Body><d:Probe><d:Types>dn:NetworkVideoTransmitter</d:Types></d:Probe></e:Body>
</e:Envelope>"""

SOAP = """<?xml version="1.0" encoding="UTF-8"?>
<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope">
 <s:Header>{security}</s:Header>
 <s:Body>{body}</s:Body>
</s:Envelope>"""

WSSE = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-"
SECURITY = f"""<Security s:mustUnderstand="1" xmlns="{WSSE}wssecurity-secext-1.0.xsd">
 <UsernameToken>
  <Username>{{user}}</Username>
  <Password Type="{WSSE}username-token-profile-1.0#PasswordDigest">{{digest}}</Password>
  <Nonce EncodingType="{WSSE}soap-message-security-1.0#Base64Binary">{{nonce}}</Nonce>
  <Created xmlns="{WSSE}wssecurity-utility-1.0.xsd">{{created}}</Created>
 </UsernameToken>
</Security>"""

DEVICE_NS = "http://www.onvif.org/ver10/device/wsdl"
MEDIA_NS = "http://www.onvif.org/ver10/media/wsdl"
SCHEMA_NS = "http://www.onvif.org/ver10/schema"
GET_TIME = f'<GetSystemDateAndTime xmlns="{DEVICE_NS}"/>'
GET_CAPABILITIES = f'<GetCapabilities xmlns="{DEVICE_NS}"><Category>Media</Category></GetCapabilities>'
GET_PROFILES = f'<GetProfiles xmlns="{MEDIA_NS}"/>'
GET_STREAM_URI = f"""<GetStreamUri xmlns="{MEDIA_NS}">
 <StreamSetup>
  <Stream xmlns="{SCHEMA_NS}">RTP-Unicast</Stream>
  <Transport xmlns="{SCHEMA_NS}"><Protocol>RTSP</Protocol></Transport>
 </StreamSetup>
 <ProfileToken>{{token}}</ProfileToken>
</GetStreamUri>"""

# rtsp:// paths of common brands, for cameras without ONVIF. Sub-streams first: 720p or less is
# enough for CleanScan and costs the network and the computer less than the main stream.
VENDOR_PATHS = [
    "/Streaming/Channels/102",  # Hikvision, sub-stream
    "/Streaming/Channels/101",  # Hikvision, main stream
    "/cam/realmonitor?channel=1&subtype=1",  # Dahua, Amcrest
    "/cam/realmonitor?channel=1&subtype=0",
    "/h264Preview_01_sub",  # Reolink
    "/h264Preview_01_main",
    "/stream2",  # TP-Link Tapo
    "/stream1",
]


class WrongPassword(ValueError):
    pass


@dataclass(slots=True)
class Camera:
    """A camera that answered the discovery probe. `address` is its ONVIF service URL."""

    address: str
    name: str = ""
    hardware: str = ""
    host: str = ""
    scopes: list[str] = field(default_factory=list)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _texts(root: ET.Element, name: str) -> list[str]:
    return [(e.text or "").strip() for e in root.iter() if _local(e.tag) == name]


def parse_probe_matches(xml: bytes) -> list[Camera]:
    """Cameras in a WS-Discovery ProbeMatches answer."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return []
    cameras = []
    for match in (e for e in root.iter() if _local(e.tag) == "ProbeMatch"):
        xaddrs = " ".join(_texts(match, "XAddrs")).split()
        scopes = " ".join(_texts(match, "Scopes")).split()
        if not xaddrs:
            continue
        info = {}
        for scope in scopes:
            for key in ("name", "hardware"):
                prefix = f"onvif://www.onvif.org/{key}/"
                if scope.startswith(prefix):
                    info[key] = unquote(scope[len(prefix) :]).replace("_", " ")
        address = next((x for x in xaddrs if x.startswith("http://")), xaddrs[0])
        cameras.append(
            Camera(
                address=address,
                name=info.get("name", ""),
                hardware=info.get("hardware", ""),
                host=urlsplit(address).hostname or "",
                scopes=scopes,
            )
        )
    return cameras


def ws_discover(timeout_s: float = 3.0, target: tuple[str, int] = MULTICAST) -> list[Camera]:
    """Send one WS-Discovery probe and collect the cameras that answer within `timeout_s`."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
    sock.settimeout(0.3)
    found: dict[str, Camera] = {}
    try:
        sock.sendto(PROBE.format(id=uuid.uuid4()).encode(), target)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            try:
                data, _ = sock.recvfrom(65535)
            except TimeoutError:
                continue
            for cam in parse_probe_matches(data):
                found.setdefault(cam.address, cam)
    except OSError:  # no network, or multicast blocked
        pass
    finally:
        sock.close()
    return list(found.values())


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def security_header(user: str, password: str, now: datetime, nonce: bytes | None = None) -> str:
    """WS-Security UsernameToken with a password digest: the password itself is never sent."""
    nonce = nonce or os.urandom(16)
    created = now.strftime("%Y-%m-%dT%H:%M:%S.000Z")
    digest = base64.b64encode(hashlib.sha1(nonce + created.encode() + password.encode()).digest()).decode()
    return SECURITY.format(
        user=_escape(user), digest=digest, nonce=base64.b64encode(nonce).decode(), created=created
    )


class OnvifClient:
    """The few ONVIF calls CleanScan needs, signed with the camera's own clock.

    Many cameras reject a signed request whose time is more than a few seconds off
    their clock, and cheap cameras are often hours off. So the camera's time is read
    first (that call needs no password) and every request is signed with it.
    """

    def __init__(self, device_url: str, user: str = "", password: str = "", timeout_s: float = 5.0) -> None:
        self.device_url = device_url
        self.user = user
        self.password = password
        self.timeout_s = timeout_s
        self.clock_offset = timedelta(0)

    def _post(self, url: str, body: str, signed: bool) -> ET.Element:
        now = datetime.now(UTC) + self.clock_offset
        security = security_header(self.user, self.password, now) if signed else ""
        headers = {"Content-Type": "application/soap+xml; charset=utf-8"}
        request = urllib.request.Request(
            url, data=SOAP.format(security=security, body=body).encode(), headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return ET.fromstring(response.read())
        except urllib.error.HTTPError as error:
            text = error.read().decode(errors="replace")
            if "NotAuthorized" in text:
                raise WrongPassword("The camera refused the user name or password.") from error
            if error.code != 401 or not self.user:
                raise
        # Some cameras want HTTP digest authentication instead of a signed message.
        passwords = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        passwords.add_password(None, url, self.user, self.password)
        opener = urllib.request.build_opener(urllib.request.HTTPDigestAuthHandler(passwords))
        plain = urllib.request.Request(
            url, data=SOAP.format(security="", body=body).encode(), headers=headers
        )
        try:
            with opener.open(plain, timeout=self.timeout_s) as response:
                return ET.fromstring(response.read())
        except urllib.error.HTTPError as error:
            if error.code in (401, 403):
                raise WrongPassword("The camera refused the user name or password.") from error
            raise

    def call(self, url: str, body: str) -> ET.Element:
        return self._post(url, body, signed=bool(self.user))

    def sync_clock(self) -> None:
        """Read the camera's UTC clock; keep our own if the camera does not say."""
        try:
            answer = self._post(self.device_url, GET_TIME, signed=False)
        except (OSError, ET.ParseError):
            return
        utc = next((e for e in answer.iter() if _local(e.tag) == "UTCDateTime"), None)
        if utc is None:
            return
        names = ("Year", "Month", "Day", "Hour", "Minute", "Second")
        try:
            camera_now = datetime(*(int(_texts(utc, n)[0]) for n in names), tzinfo=UTC)
        except (IndexError, ValueError):
            return
        self.clock_offset = camera_now - datetime.now(UTC)

    def stream_uri(self) -> str:
        """The camera's rtsp:// address with the user name and password in it."""
        self.sync_clock()
        caps = self.call(self.device_url, GET_CAPABILITIES)
        media = next(
            (x for e in caps.iter() if _local(e.tag) == "Media" for x in _texts(e, "XAddr") if x),
            self.device_url,
        )
        answer = self.call(media, GET_PROFILES)
        profiles = []
        for profile in (e for e in answer.iter() if _local(e.tag) == "Profiles"):
            widths = [int(w) for w in _texts(profile, "Width") if w.isdigit()]
            profiles.append((profile.get("token", ""), widths[0] if widths else 0))
        if not profiles:
            raise ValueError("The camera reported no video profiles.")
        answer = self.call(media, GET_STREAM_URI.format(token=_escape(pick_profile(profiles))))
        uri = next((u for u in _texts(answer, "Uri") if u), None)
        if uri is None:
            raise ValueError("The camera did not return a video address.")
        return with_credentials(uri, self.user, self.password)


def pick_profile(profiles: list[tuple[str, int]]) -> str:
    """Token of the profile whose width is closest to 1280: enough detail, less load than 4K."""
    sized = [p for p in profiles if p[1] >= 640] or profiles
    return min(sized, key=lambda p: abs(p[1] - 1280))[0]


def with_credentials(uri: str, user: str, password: str) -> str:
    """rtsp://host/path -> rtsp://user:password@host/path (left alone if it already has a user)."""
    parts = urlsplit(uri)
    if not user or parts.username or not parts.hostname:
        return uri
    netloc = f"{quote(user, safe='')}:{quote(password, safe='')}@{parts.hostname}"
    if parts.port:
        netloc += f":{parts.port}"
    return urlunsplit(parts._replace(netloc=netloc))


def hide_password(uri: str) -> str:
    """rtsp://user:secret@host/path -> rtsp://user:***@host/path, for showing on screen."""
    parts = urlsplit(uri)
    if parts.password is None:
        return uri
    netloc = f"{parts.username}:***@{parts.hostname}" + (f":{parts.port}" if parts.port else "")
    return urlunsplit(parts._replace(netloc=netloc))


def grab_frame(uri: str, timeout_s: float = 6.0) -> np.ndarray | None:
    """One picture from a camera, stream or video file (the middle of a file), or None."""
    if uri.isdigit():
        cap = cv2.VideoCapture(int(uri))
    elif "://" in uri:
        ms = int(timeout_s * 1000)
        params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms]
        cap = cv2.VideoCapture(uri, cv2.CAP_FFMPEG, params)
    else:
        cap = cv2.VideoCapture(uri)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frames // 2)
    try:
        ok, image = cap.read() if cap.isOpened() else (False, None)
        return image if ok else None
    finally:
        cap.release()


@dataclass(slots=True)
class Connection:
    uri: str  # what CleanScan opens: rtsp:// with credentials, a file path or a webcam index
    frame: np.ndarray
    how: str  # "onvif", "rtsp path", "address" or "file"


Grab = Callable[[str, float], "np.ndarray | None"]


def connect(
    address: str, user: str = "", password: str = "", timeout_s: float = 6.0, grab: Grab = grab_frame
) -> Connection:
    """Turn what the owner typed (an IP address, an ONVIF or rtsp:// URL, or a video file) into a
    working video address and one picture from it. Raises ValueError with advice if nothing works."""
    address = address.strip()
    if not address:
        raise ValueError("Type the camera's IP address, for example 192.168.1.64.")

    if "://" not in address and (address.isdigit() or os.path.exists(address)):
        if (frame := grab(address, timeout_s)) is not None:
            return Connection(address, frame, "file")
        raise ValueError(f"Cannot read a picture from {address}.")
    if "://" not in address and (
        address.startswith(("/", "~", ".")) or address.lower().endswith((".mp4", ".mov", ".avi", ".mkv"))
    ):
        raise ValueError(f"No such file: {address}")

    if address.startswith(("rtsp://", "rtsps://")):
        uri = with_credentials(address, user, password)
        if (frame := grab(uri, timeout_s)) is not None:
            return Connection(uri, frame, "address")
        raise ValueError("No picture from this address. Check the address, user name and password.")

    if "://" in address:  # an ONVIF service URL from discovery, or one the owner typed
        host = urlsplit(address).hostname or ""
        device_url = address
    else:
        host = address.split("/")[0].split(":")[0]
        device_url = f"http://{address.split('/')[0]}/onvif/device_service"

    try:
        uri = OnvifClient(device_url, user, password, timeout_s).stream_uri()
        if (frame := grab(uri, timeout_s)) is not None:
            return Connection(uri, frame, "onvif")
    except WrongPassword:
        raise
    except (OSError, ValueError, ET.ParseError):
        pass  # no ONVIF, or ONVIF turned off: try the brands' usual addresses

    for path in VENDOR_PATHS:
        uri = with_credentials(f"rtsp://{host}:554{path}", user, password)
        if (frame := grab(uri, min(timeout_s, 4.0))) is not None:
            return Connection(uri, frame, "rtsp path")
    raise ValueError(
        f"No picture from {host}. Check that the camera is on and on the same network as this "
        "computer, or type its rtsp:// address from the camera's manual."
    )
