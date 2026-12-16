"""
Phone access for Shapeshot.

Off by default: the server only listens on 127.0.0.1. Run start-with-phone.bat
(SHAPESHOT_PHONE=1) to listen on your network so the Android app can connect.

Security:
- A random pairing key (config.json, never leaves your PC except via the QR code).
  The phone sends it once to /pair and gets an HttpOnly cookie.
- Every request from another device needs that cookie. Requests from this PC
  must use the 127.0.0.1/localhost address (blocks DNS-rebinding tricks).
- 10 wrong keys from one address in 10 minutes = locked out for 10 minutes.
- POSTs need an "X-Shapeshot: 1" header, so random websites can't submit forms.
- PC-only actions (open folder, pairing info, reset key) are refused from phones.
- Use Tailscale for access away from home. NEVER port-forward this on your router.
"""
from __future__ import annotations

import hmac
import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path

from flask import Blueprint, jsonify, make_response, redirect, request

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / "config.json"
PHONE_ENABLED = os.environ.get("SHAPESHOT_PHONE") == "1"
COOKIE = "ss_key"
LOCAL_IPS = {"127.0.0.1", "::1"}
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}
PC_ONLY = ("/api/open/", "/api/phone")

bp = Blueprint("phone", __name__)
_fails: dict[str, list[float]] = {}


# ------------------------------------------------------------------ key
def _load() -> dict:
    try:
        return json.loads(CONFIG.read_text())
    except Exception:
        return {}


def _save(cfg: dict) -> None:
    CONFIG.write_text(json.dumps(cfg, indent=2))


def new_key() -> str:
    alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O/1/I mix-ups
    raw = "".join(secrets.choice(alphabet) for _ in range(20))  # ~100 bits
    return "-".join(raw[i:i + 5] for i in range(0, 20, 5))


def get_key() -> str:
    cfg = _load()
    if not cfg.get("phone_key"):
        cfg["phone_key"] = new_key()
        _save(cfg)
    return cfg["phone_key"]


def _key_ok(given: str | None) -> bool:
    if not given:
        return False
    norm = given.strip().upper().replace(" ", "")
    return hmac.compare_digest(norm.encode(), get_key().encode())


# --------------------------------------------------------------- checks
def is_local() -> bool:
    host = request.host.rsplit(":", 1)[0] if not request.host.startswith("[") else request.host.split("]")[0] + "]"
    return request.remote_addr in LOCAL_IPS and host in LOCAL_HOSTS


def _locked(ip: str) -> bool:
    now = time.time()
    _fails[ip] = [t for t in _fails.get(ip, []) if now - t < 600]
    return len(_fails[ip]) >= 10


def _deny(status: int, msg: str):
    if request.path.startswith(("/api/", "/files/")):
        return jsonify(error=msg), status
    return make_response(_page(msg), status)


def _page(msg: str) -> str:
    return f"""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Shapeshot</title><body style="background:#0d0f13;color:#e8e6e1;font:16px system-ui;padding:28px;text-align:center">
<h2 style="color:#ffb02e">Shapeshot</h2><p>{msg}</p>
<p style="color:#8b919c;font-size:14px">On your PC, open Shapeshot and click <b>Phone</b> to see the pairing QR code.</p>
<a href="shapeshot://setup" style="display:inline-block;margin-top:12px;padding:12px 20px;border-radius:10px;
background:#ffb02e;color:#1d1200;text-decoration:none;font-weight:600">Pair again</a></body>"""


def guard():
    """Flask before_request hook. Returns a response to block, or None to allow."""
    if request.method == "POST" and request.headers.get("X-Shapeshot") != "1":
        return _deny(403, "Blocked: missing app header.")
    if is_local():
        return None
    if request.remote_addr in LOCAL_IPS:
        return _deny(403, "Blocked: open Shapeshot at http://127.0.0.1 on this PC.")
    if not PHONE_ENABLED:
        return _deny(403, "Phone access is off. Start Shapeshot with start-with-phone.bat.")
    if request.path.startswith(PC_ONLY):
        return _deny(403, "That only works on the PC.")
    if request.path == "/pair":
        return None  # checks the key itself (with lockout)
    if _key_ok(request.cookies.get(COOKIE)):
        return None
    return _deny(401, "This phone isn't paired (or the key was reset).")


# --------------------------------------------------------------- routes
@bp.get("/pair")
def pair():
    ip = request.remote_addr or "?"
    if _locked(ip):
        return _deny(429, "Too many wrong keys. Wait 10 minutes and try again.")
    if not _key_ok(request.args.get("key")):
        _fails.setdefault(ip, []).append(time.time())
        return _deny(401, "Wrong pairing key.")
    _fails.pop(ip, None)
    resp = redirect("/m")
    resp.set_cookie(COOKIE, get_key(), max_age=365 * 24 * 3600, httponly=True, samesite="Strict")
    return resp


def _addresses(port: int) -> list[dict]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))  # no packet is sent
            ips.add(s.getsockname()[0])
    except Exception:
        pass
    exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
    try:
        out = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=3)
        ips.update(line.strip() for line in out.stdout.splitlines() if line.strip())
    except Exception:
        pass

    tailnet = ipaddress.ip_network("100.64.0.0/10")
    result = []
    for ip in ips:
        try:
            a = ipaddress.ip_address(ip)
        except ValueError:
            continue
        if a.is_loopback or a.is_link_local:
            continue
        if a in tailnet:
            label, order = "Tailscale - works anywhere", 0
        elif a.is_private:
            label, order = "Home Wi-Fi only", 1
        else:
            continue
        url = f"http://{ip}:{port}"
        result.append({"ip": ip, "label": label, "url": url, "order": order})
    return sorted(result, key=lambda r: (r["order"], r["ip"]))


@bp.get("/api/phone")
def phone_info():
    from flask import current_app
    port = current_app.config.get("PORT", 7861)
    key = get_key()
    addrs = _addresses(port) if PHONE_ENABLED else []
    for a in addrs:
        a["pair_url"] = f"{a['url']}/pair?key={key}"
    return jsonify(enabled=PHONE_ENABLED, key=key, port=port, addresses=addrs)


@bp.post("/api/phone/reset")
def phone_reset():
    cfg = _load()
    cfg["phone_key"] = new_key()
    _save(cfg)
    return jsonify(ok=True, key=cfg["phone_key"])
