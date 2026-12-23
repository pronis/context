"""Device tokens for the app on the friend's website (D.212).

The app signs in once through the site (Google, behind oauth2-proxy) and gets a token for that
device, which it sends as `Authorization: Bearer pdt_...` straight to the web listener. The
token stands for a tailnet login: `guests.web_door` turns it into `Tailscale-User-Login`, so
Sharing and the limits judge it as they judge a tailnet guest.

Only the SHA-256 of a token is stored. A sign-in code (`pdc_...`) lives in memory for two
minutes, is bound to the app's PKCE challenge and is taken by the first attempt. Nothing here
logs a token, a code, a verifier or an address."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import logging
import os
import re
import secrets
import tempfile
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlencode

logger = logging.getLogger("context")

TOKEN_PREFIX = "pdt_"
CODE_PREFIX = "pdc_"
CODE_TTL_S = 120.0
CODES_PER_LOGIN = 8
#: A chat stream is many requests: the file is written for last-used at most this often.
PERSIST_EVERY_S = 3600.0
DAY_S = 86400.0

CHALLENGE = re.compile(r"[A-Za-z0-9_-]{43}")
STATE = re.compile(r"[A-Za-z0-9_-]{16,128}")
VERIFIER = re.compile(r"[A-Za-z0-9._~-]{43,128}")
# Loopback with a port the desktop app picked, or the Android deep link; nothing else is a
# place a code may be sent. No query, fragment or userinfo can match.
LOOPBACK = re.compile(r"http://127\.0\.0\.1:([1-9][0-9]{3,4})/callback")
DEEP_LINK = "pronis://link"
DEVICE_MAX = 60
HEX12 = re.compile(r"[0-9a-f]{12}")


class Unreadable(Exception):
    """The store file exists and cannot be read as ours; it is never written over."""


def digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def challenge_of(verifier: str) -> str:
    raw = hashlib.sha256(verifier.encode()).digest()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def redirect_ok(redirect: str) -> bool:
    if redirect == DEEP_LINK:
        return True
    found = LOOPBACK.fullmatch(redirect)
    return bool(found) and 1024 <= int(found.group(1)) <= 65535


def clean_device(name: str) -> str:
    kept = "".join(c for c in name if unicodedata.category(c)[0] != "C")
    return kept.strip()


def parse_link(fields: dict[str, list[str]]) -> dict[str, str] | None:
    """The link request's five fields, or None when any is missing, repeated or invalid."""
    one: dict[str, str] = {}
    for key in ("challenge", "method", "redirect", "state", "device"):
        values = fields.get(key, [])
        if len(values) != 1:
            return None
        one[key] = values[0]
    one["device"] = clean_device(one["device"])
    if (CHALLENGE.fullmatch(one["challenge"]) and one["method"] == "S256"
            and redirect_ok(one["redirect"]) and STATE.fullmatch(one["state"])
            and 1 <= len(one["device"]) <= DEVICE_MAX):  # fmt: skip
        return one
    return None


def redirect_to(redirect: str, **query: str) -> str:
    return f"{redirect}?{urlencode(query)}"


#: No outside resource of any kind, and the page may not be framed.
PAGE_HEADERS = {
    "cache-control": "no-store",
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'none'; style-src 'unsafe-inline'; "
                               "frame-ancestors 'none'; base-uri 'none'",
}
_STYLE = ("body{font:16px/1.5 system-ui,sans-serif;max-width:28rem;margin:3rem auto;padding:0 1rem}"
          "button,.cancel{font:inherit;padding:.5rem 1.1rem;margin-right:.75rem}")


def page(title: str, body: str) -> str:
    return ("<!doctype html><html lang=en><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'>"
            f"<title>{html.escape(title)}</title><style>{_STYLE}</style>"
            f"<h1>{html.escape(title)}</h1>{body}</html>")


def invalid_page() -> str:
    return page("This link is not valid", "<p>Go back to the app and sign in again.</p>")


def consent_page(email: str, link: dict[str, str]) -> str:
    esc = html.escape
    hidden = "".join(f"<input type=hidden name={k} value='{esc(v, quote=True)}'>"
                     for k, v in link.items())  # fmt: skip
    cancel = redirect_to(link["redirect"], error="access_denied", state=link["state"])
    return page("Link this device?", (
        f"<p>The device <b>{esc(link['device'])}</b> asks to use your assistant as "
        f"<b>{esc(email)}</b>.</p><p>Allow it only if you just started this in the app.</p>"
        f"<form method=post action=/app/link>{hidden}<button type=submit>Allow</button>"
        f"<a class=cancel href='{esc(cancel, quote=True)}'>Cancel</a></form>"))


class Devices:
    """The linked devices (token hash -> login, device, created, last used) and the sign-in
    codes waiting to be exchanged. One object is shared by the web listener and the owner's
    routes. The file is read once, lazily; a file whose content is not ours stays unread and is
    never written, and every token is then refused (`Unreadable`); a read that fails with an
    OS error refuses only that request and is tried again on the next."""

    def __init__(self, path: str | Path, per_login: int = 5, idle_days: int = 30,
                 clock: Callable[[], float] = time.time, max_days: int = 90) -> None:
        self.path = Path(path).expanduser()
        self.per_login = max(1, per_login)
        self.idle_days = max(1, idle_days)
        self.max_days = max(1, max_days)
        self.clock = clock
        self._devices: dict[str, dict] | None = None
        self._failed = False
        self._saved: dict[str, float] = {}
        self._codes: dict[str, dict] = {}

    def _load(self) -> dict[str, dict]:
        if self._failed:
            raise Unreadable
        if self._devices is not None:
            return self._devices
        try:
            text = self.path.read_bytes()
        except FileNotFoundError:
            text = None
        except OSError as exc:  # a read that fails today may work next request: nothing sticks
            logger.warning("the device tokens file %s could not be read this time (%s)",
                           self.path, type(exc).__name__)
            raise Unreadable from exc
        try:
            raw = ({"version": 1, "devices": {}} if text is None
                   else json.loads(text.decode("utf-8")))
            devices = raw["devices"]
            if raw.get("version") != 1 or not isinstance(devices, dict):
                raise ValueError("shape")
            for key, entry in devices.items():
                if not (isinstance(key, str) and isinstance(entry["login"], str)
                        and isinstance(entry["device"], str)
                        and all(isinstance(entry[f], int | float)
                                for f in ("created", "last_used"))):  # fmt: skip
                    raise ValueError("entry")
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            self._failed = True
            logger.error("the device tokens file %s cannot be read (%s); every device token is "
                         "refused and the file is left as it is", self.path, type(exc).__name__)
            raise Unreadable from exc
        self._devices = devices
        self._saved = {k: float(e["last_used"]) for k, e in devices.items()}
        return devices

    def _save(self) -> None:
        devices = self._load()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".web-devices-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump({"version": 1, "devices": devices}, out)
                out.flush()
                os.fsync(out.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        self._saved = {k: float(e["last_used"]) for k, e in devices.items()}

    def readable(self) -> bool:
        try:
            self._load()
        except Unreadable:
            return False
        return True

    # -- sign-in codes -----------------------------------------------------------------------

    def new_code(self, login: str, link: dict[str, str]) -> str:
        now = self.clock()
        for old, entry in list(self._codes.items()):
            if entry["expires"] < now:
                del self._codes[old]
        mine = [c for c, e in self._codes.items() if e["login"] == login]
        for old in mine[: max(0, len(mine) - CODES_PER_LOGIN + 1)]:
            del self._codes[old]
        code = CODE_PREFIX + secrets.token_urlsafe(32)
        self._codes[code] = {"login": login, "challenge": link["challenge"],
                             "redirect": link["redirect"], "device": link["device"],
                             "expires": now + CODE_TTL_S}  # fmt: skip
        return code

    def take_code(self, code: str, verifier: str) -> dict | None:
        """The code's entry when it is fresh and the verifier answers its challenge. The code
        is gone after any attempt."""
        entry = self._codes.pop(code, None)
        if entry is None or entry["expires"] < self.clock() or not VERIFIER.fullmatch(verifier):
            return None
        if not secrets.compare_digest(challenge_of(verifier), entry["challenge"]):
            return None
        return entry

    # -- tokens ------------------------------------------------------------------------------

    def add(self, login: str, device: str) -> str:
        devices = self._load()
        now = self.clock()
        mine = sorted((k for k, e in devices.items() if e["login"] == login),
                      key=lambda k: devices[k]["last_used"])  # fmt: skip
        for old in mine[: max(0, len(mine) - self.per_login + 1)]:
            del devices[old]
        token = TOKEN_PREFIX + secrets.token_urlsafe(32)
        devices[digest(token)] = {"login": login, "device": device, "created": int(now),
                                  "last_used": int(now)}  # fmt: skip
        self._save()
        return token

    def lookup(self, token: str) -> tuple[str, dict] | None:
        """(hash, entry) of a live token, or None for an unknown, idle or too old one; a too old
        one is removed. Does not mark it used: the caller does, once the login is accepted."""
        devices = self._load()
        key = digest(token)
        entry = devices.get(key)
        now = self.clock()
        if entry is None or now - entry["last_used"] > self.idle_days * DAY_S:
            return None
        if now - entry["created"] > self.max_days * DAY_S:
            try:
                self.remove(key)
            except OSError as exc:  # still refused: the age check runs on every use
                logger.warning("the device tokens file could not drop an old token (%s)",
                               type(exc).__name__)
            return None
        return key, entry

    def used(self, key: str) -> None:
        """Record a use of an accepted login; the file is written at most hourly."""
        entry = self._load().get(key)
        if entry is None:
            return
        now = self.clock()
        entry["last_used"] = int(now)
        if now - self._saved.get(key, 0) >= PERSIST_EVERY_S:
            try:
                self._save()
            except OSError as exc:  # a last-used date is not worth refusing the request over
                logger.warning("the device tokens file could not record a last use (%s)",
                               type(exc).__name__)

    def remove_login(self, login: str) -> None:
        """Every token of a login the owner took off the list."""
        devices = self._load()
        gone = [k for k, e in devices.items() if e["login"] == login]
        for key in gone:
            del devices[key]
        if gone:
            self._save()

    def remove(self, key: str) -> bool:
        devices = self._load()
        if devices.pop(key, None) is None:
            return False
        self._save()
        return True

    def revoke_prefix(self, short: str) -> bool:
        devices = self._load()
        hit = [k for k in devices if k.startswith(short)]
        for key in hit:
            del devices[key]
        if hit:
            self._save()
        return bool(hit)

    def listing(self) -> list[dict]:
        rows = [{"id": k[:12], "login": e["login"], "device": e["device"],
                 "created": e["created"], "last_used": e["last_used"]}
                for k, e in self._load().items()]  # fmt: skip
        rows.sort(key=lambda r: -r["last_used"])
        rows.sort(key=lambda r: r["login"])
        return rows
