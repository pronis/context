#!/usr/bin/python3
"""A stand-in for `jarvis serve`: reads its port from argv and its bearer from the config.toml
under OPENJARVIS_HOME, as the real engine does, and echoes what it is sent."""

import json
import os
import secrets
import sys
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

argv = sys.argv[1:]
port = int(argv[argv.index("--port") + 1])
home = Path(os.environ["OPENJARVIS_HOME"])
config = tomllib.loads((home / "config.toml").read_text())
BEARER = "Bearer " + config["server"]["auth"]["api_key"]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # silence
        pass

    def _send(self, status, ctype, body):
        self.send_response(status)
        self.send_header("content-type", ctype)
        self.send_header("access-control-allow-origin", "*")  # the door must drop this
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def handle_any(self):
        length = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(length).decode() if length else ""
        if self.headers.get("transfer-encoding", "").lower() == "chunked":  # as uvicorn reads one
            parts = []
            while size := int(self.rfile.readline().split(b";")[0] or b"0", 16):
                parts.append(self.rfile.read(size))
                self.rfile.readline()
            self.rfile.readline()
            body = b"".join(parts).decode()
        if self.headers.get("authorization") != BEARER:
            return self._send(401, "application/json", b'{"detail":"bad key"}')
        if self.path == "/health":
            return self._send(200, "application/json", b'{"status":"ok"}')
        if self.path.startswith("/sse") or self.path.startswith("/slow"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("access-control-allow-origin", "*")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            for i in range(3):
                data = f"data: {i}\n\n".encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                self.wfile.flush()
                time.sleep(0.5 if self.path.startswith("/slow") else 0)
            self.wfile.write(b"0\r\n\r\n")
            return None
        if "/oauth/start" in self.path:  # the consent page's address, as the engine names it
            query = parse_qs(urlparse(self.path).query)
            auth = urlencode({"state": secrets.token_urlsafe(16),
                              "login_hint": query.get("login_hint", [""])[0],
                              "redirect_uri": os.environ.get("OPENJARVIS_OAUTH_REDIRECT_URI", "")})
            body = json.dumps({"auth_url": f"https://accounts.google.com/o/oauth2/v2/auth?{auth}"})
            return self._send(200, "application/json", body.encode())
        seen = {
            "method": self.command, "path": self.path, "body": body,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "pid": os.getpid(),
            "env": {k: v for k, v in os.environ.items()},
            "argv": argv,
            "cwd": os.getcwd(),
            "passwd": Path("/etc/passwd").read_text(),
            "mountinfo": Path("/proc/self/mountinfo").read_text(),
        }  # fmt: skip
        return self._send(200, "application/json", json.dumps(seen).encode())

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = handle_any


host = argv[argv.index("--host") + 1] if "--host" in argv else "127.0.0.1"
ThreadingHTTPServer((host, port), Handler).serve_forever()
