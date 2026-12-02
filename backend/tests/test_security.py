"""Regression tests for the Phase 9 security review.

Each test pins one finding: a crafted JPEG that slipped past the size check, cookies that kept
working after logout, a rate limit that trusted client-written X-Forwarded-For, loose Host
parsing, unsafe-but-accepted configurations, and 500s / missing headers on error responses.
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys

import cv2
import numpy as np
import pytest

import backend.app.config as config_module
from backend.app.config import REPO_ROOT, ConfigError, load_settings
from backend.app.vision.frames import FrameError, decode_jpeg, jpeg_size
from backend.tests.conftest import ORIGIN, TOKEN

STRONG_TOKEN = "Zq3-vT8pL0wX_e7mN4rB2kY9"
STRONG_SECRET = "9f2c4e7a1b8d3f6e0c5a2d9b7e4f1a8c3d6b0e9f2a5c8d1e4b7a0f3c6e9d2b5a"


# ----------------------------------------------------------------------------- JPEG helpers
def gray_jpeg(width: int, height: int) -> bytes:
    img = np.full((height, width), 128, np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 50])
    assert ok
    return buf.tobytes()


def smuggle_fake_sof(real: bytes, fake_w: int = 640, fake_h: int = 480) -> bytes:
    """Hide a small fake SOF inside an APP1 segment, reachable only by mis-reading a stuffed
    FF 00 byte pair as a marker with a length. libjpeg skips FF 00 as junk, skips APP1 by its
    length and decodes the real (large) frame header that follows."""
    fake_sof = bytes([0xFF, 0xC0, 0x00, 0x0B, 0x08]) + struct.pack(">HH", fake_h, fake_w) + bytes([1, 1, 0x11, 0])
    pad = b"ABCD"
    app1 = b"\xFF\xE1" + struct.pack(">H", 2 + len(pad) + len(fake_sof)) + pad + fake_sof
    bogus_len = 4 + len(pad) + 2
    return b"\xFF\xD8" + b"\xFF\x00" + struct.pack(">H", bogus_len) + app1 + real[2:]


# ----------------------------------------------------------------------------- frames
def test_smuggled_frame_header_cannot_bypass_size_limit():
    real = gray_jpeg(4000, 4000)  # 48 MB once decoded; the limit is 1920 px per side
    evil = smuggle_fake_sof(real)
    with pytest.raises(FrameError):
        jpeg_size(evil)
    with pytest.raises(FrameError):
        decode_jpeg(evil, 2_000_000, 1920)


@pytest.mark.parametrize("data", [
    b"\xFF\xD8\xFF\x00\x00\x10" + b"\x00" * 32,          # stuffed byte where a marker must be
    b"\xFF\xD8\xFF\xD9" + b"\x00" * 32,                  # EOI before any frame header
    b"\xFF\xD8\xFF\xD0" + b"\x00" * 32,                  # restart marker in the header
    b"\xFF\xD8\xFF\xE0\x40\x00" + b"\x00" * 16,          # segment longer than the file
    b"\xFF\xD8\x12\x34\x56\x78",                         # junk instead of a marker
])
def test_malformed_headers_rejected(data):
    with pytest.raises(FrameError):
        jpeg_size(data)


def test_normal_frames_still_decode():
    data = gray_jpeg(640, 480)
    assert jpeg_size(data) == (640, 480)
    assert decode_jpeg(data, 2_000_000, 1920).shape == (480, 640, 3)
    # fill bytes before a marker are legal and must keep working
    padded = data[:2] + b"\xFF" + data[2:]
    assert decode_jpeg(padded, 2_000_000, 1920).shape == (480, 640, 3)


def test_opencv_pixel_ceiling_is_active():
    """The library-level ceiling is read on the first decode of a process, so check it in a
    fresh interpreter that imports the backend first, exactly like the server does."""
    code = (
        "import backend.app, cv2, numpy as np\n"
        "img = np.zeros((4200, 4200), np.uint8)\n"
        "buf = cv2.imencode('.jpg', img)[1]\n"
        "try:\n"
        "    out = cv2.imdecode(buf, cv2.IMREAD_COLOR)\n"
        "    print('decoded' if out is not None else 'none')\n"
        "except cv2.error:\n"
        "    print('blocked')\n"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "OPENCV_IO_MAX_IMAGE_PIXELS"}
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
                         capture_output=True, text=True, timeout=60)
    assert out.stdout.strip() in {"blocked", "none"}, out.stdout + out.stderr


def test_websocket_rejects_smuggled_frame(make_client):
    client, _ = make_client(loader=lambda s: (_NoPeople(), _ready()))
    evil = smuggle_fake_sof(gray_jpeg(4000, 4000))
    hdr = {"Origin": ORIGIN, "Host": "localhost:8000"}
    with client.websocket_connect("/ws/stream", headers=hdr) as ws:
        assert json.loads(ws.receive_text())["type"] == "ready"
        ws.send_text(json.dumps({"type": "start", "name": "bomb"}))
        assert json.loads(ws.receive_text())["type"] == "session"
        ws.send_bytes(evil)
        msg = json.loads(ws.receive_text())
        assert msg["type"] == "error" and msg["code"] == "bad_frame", msg


class _NoPeople:
    name = "none"

    def detect(self, frame, conf=0.25, iou=0.5):
        return np.zeros((0, 6), dtype=float)


def _ready():
    from backend.app.vision.detector import DetectorInfo
    return DetectorInfo(status="ready", name="none", model="none", device="cpu")


# ----------------------------------------------------------------------------- sessions
def test_logout_revokes_copied_cookie(make_client):
    client, _ = make_client(access_token=TOKEN)
    assert client.post("/api/auth/login", json={"token": TOKEN}, headers={"Origin": ORIGIN}).status_code == 200
    copied = client.cookies.get("sv_session")
    assert client.post("/api/auth/logout", headers={"Origin": ORIGIN}).status_code == 200
    client.cookies.clear()
    stolen = {"Cookie": f"sv_session={copied}"}
    assert client.get("/api/sessions", headers=stolen).status_code == 401
    assert client.get("/api/auth/status", headers=stolen).json()["authenticated"] is False
    with client.websocket_connect("/ws/stream", headers={"Origin": ORIGIN, "Host": "localhost:8000", **stolen}) as ws:
        assert json.loads(ws.receive_text())["code"] == "auth_required"
    # a fresh login still works
    assert client.post("/api/auth/login", json={"token": TOKEN}, headers={"Origin": ORIGIN}).status_code == 200
    assert client.get("/api/sessions").status_code == 200


def test_rate_limit_not_bypassed_by_forwarded_for(make_client):
    client, _ = make_client(access_token=TOKEN, trust_proxy=True)
    codes = [
        client.post("/api/auth/login", json={"token": f"wrong{i}"},
                    headers={"Origin": ORIGIN, "X-Forwarded-For": f"10.0.{i}.1"}).status_code
        for i in range(7)
    ]
    assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]


# ----------------------------------------------------------------------------- hosts / headers / input
@pytest.mark.parametrize("host,status", [
    ("localhost:8000", 200), ("LOCALHOST:8000", 200), ("127.0.0.1", 200), ("[::1]:8000", 200),
    ("[::1].attacker.example", 400), ("[::1]@attacker.example", 400),
    ("localhost:8000@attacker.example", 400), ("localhost.:8000", 400), ("attacker.example", 400),
])
def test_host_header_parsed_strictly(make_client, host, status):
    client, _ = make_client()
    assert client.get("/api/config", headers={"Host": host}).status_code == status


def test_error_responses_carry_security_headers(make_client):
    client, _ = make_client(access_token=TOKEN)
    for r in (client.get("/api/sessions"), client.get("/", headers={"Host": "attacker.example"}),
              client.put("/api/settings", json={}, headers={"Origin": "https://evil.example"})):
        assert r.status_code in (400, 401, 403)
        assert "default-src 'self'" in r.headers["content-security-policy"]
        assert r.headers["x-frame-options"] == "DENY"
        assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("body", [
    '{"confidence": NaN, "low_confidence": 0.15}',
    '{"line": {"x1": NaN, "y1": 0.5, "x2": 0.9, "y2": 0.5}}',
    '{"max_capacity": 1e400}',
    '{"min_box_height": Infinity}',
])
def test_non_finite_numbers_get_422_not_500(make_client, body):
    client, state = make_client()
    r = client.put("/api/settings", content=body, headers={"Origin": ORIGIN, "Content-Type": "application/json"})
    assert r.status_code == 422, r.text
    assert "NaN" not in r.text and "Infinity" not in r.text
    assert state.store.get_settings() is None


# ----------------------------------------------------------------------------- configuration
_ENV_KEYS = ["ENVIRONMENT", "APP_ENV", "HOST", "ACCESS_TOKEN", "SECRET_KEY", "SSL_CERTFILE", "SSL_KEYFILE",
             "TRUST_PROXY", "FORWARDED_ALLOW_IPS", "ALLOWED_HOSTS", "ALLOWED_ORIGINS", "COOKIE_SAMESITE",
             "STORAGE_BACKEND", "SUPABASE_URL", "SUPABASE_SERVICE_ROLE_KEY"]


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(config_module, "_load_dotenv", lambda: None)
    for k in _ENV_KEYS:
        monkeypatch.delenv(k, raising=False)

    def _set(**values):
        for k in _ENV_KEYS:
            monkeypatch.delenv(k, raising=False)
        for k, v in values.items():
            monkeypatch.setenv(k, v)
    return _set


def test_lan_binding_requires_access_token(env):
    env(HOST="0.0.0.0", ALLOWED_HOSTS="localhost,192.168.1.20")
    with pytest.raises(ConfigError, match="ACCESS_TOKEN"):
        load_settings()
    env(HOST="0.0.0.0", ALLOWED_HOSTS="localhost,192.168.1.20", ACCESS_TOKEN=STRONG_TOKEN)
    assert load_settings().auth_enabled
    env(HOST="127.0.0.1")
    assert not load_settings().auth_enabled  # local-only development stays zero-setup


def test_supabase_public_keys_rejected_server_keys_accepted(env):
    """A publishable / anon key can't write (RLS) - refuse it at start-up instead of failing silently."""
    from backend.tests.test_storage import _fake_jwt

    supa = dict(STORAGE_BACKEND="supabase", SUPABASE_URL="https://abcd.supabase.co")
    for public in ("sb_publishable_" + "x" * 24, _fake_jwt("anon")):
        env(**supa, SUPABASE_SERVICE_ROLE_KEY=public)
        with pytest.raises(ConfigError, match="public"):
            load_settings()
    for server_key in ("sb_secret_" + "y" * 24, _fake_jwt("service_role")):
        env(**supa, SUPABASE_SERVICE_ROLE_KEY=server_key)
        assert load_settings().supabase_service_role_key == server_key


def test_wildcard_hosts_require_access_token(env):
    env(ALLOWED_HOSTS="*")
    with pytest.raises(ConfigError, match="DNS-rebinding"):
        load_settings()
    env(ALLOWED_HOSTS="*", ACCESS_TOKEN=STRONG_TOKEN)
    assert load_settings().allowed_hosts == ("*",)


def test_weak_or_reused_secrets_rejected(env):
    env(ACCESS_TOKEN="aaaaaaaaaaaaaaaaaaaa")
    with pytest.raises(ConfigError, match="too easy"):
        load_settings()
    env(ACCESS_TOKEN="short")
    with pytest.raises(ConfigError, match="16"):
        load_settings()
    prod = dict(ENVIRONMENT="production", TRUST_PROXY="true", ACCESS_TOKEN=STRONG_TOKEN)
    env(**prod, SECRET_KEY="b" * 40)
    with pytest.raises(ConfigError, match="SECRET_KEY is too easy"):
        load_settings()
    env(**prod, SECRET_KEY=STRONG_TOKEN + STRONG_TOKEN)  # long enough, but...
    assert load_settings()
    env(ENVIRONMENT="production", TRUST_PROXY="true", ACCESS_TOKEN=STRONG_SECRET, SECRET_KEY=STRONG_SECRET)
    with pytest.raises(ConfigError, match="different"):
        load_settings()


def test_production_requires_https(env):
    base = dict(ENVIRONMENT="production", ACCESS_TOKEN=STRONG_TOKEN, SECRET_KEY=STRONG_SECRET)
    env(**base)
    with pytest.raises(ConfigError, match="HTTPS"):
        load_settings()
    env(**base, TRUST_PROXY="true")
    s = load_settings()
    assert s.is_production and s.cookie_secure and s.forwarded_allow_ips == "127.0.0.1,::1"


def test_proxy_trust_must_be_explicit(env):
    env(TRUST_PROXY="true", FORWARDED_ALLOW_IPS="*")
    with pytest.raises(ConfigError, match="fake their IP"):
        load_settings()
    env(TRUST_PROXY="true", FORWARDED_ALLOW_IPS="10.0.0.0/8")
    assert load_settings().forwarded_allow_ips == "10.0.0.0/8"


def test_samesite_none_rejected(env):
    env(COOKIE_SAMESITE="none")
    with pytest.raises(ConfigError, match="strict or lax"):
        load_settings()
