#!/usr/bin/env python3
"""A loopback HTTP server for tests/e2e_catalog_refresh.sh.

usage: lib_catalog_server.py ROOT PORTFILE LOGFILE

GET /<dir>/<file> serves ROOT/<dir>/<file> with an ETag (sha256 of the body) and answers 304 to a
matching If-None-Match. Three names are special: /slow/* sleeps 30 s first, /big/* streams 5 MiB of
spaces, a missing file is a 404. Every request is logged as one line: `GET <path> <header names>`
plus the User-Agent and whether If-None-Match was present.
"""

import contextlib
import hashlib
import http.server
import pathlib
import sys
import time

ROOT = pathlib.Path(sys.argv[1])
LOG = pathlib.Path(sys.argv[3])


class Handler(http.server.BaseHTTPRequestHandler):
    """Serves the fixture directories and records what the client sent."""

    protocol_version = "HTTP/1.1"

    def handle(self) -> None:
        """Handles a connection; a client that hangs up mid-answer is not an error."""
        with contextlib.suppress(ConnectionError):
            super().handle()

    def log_message(self, *_args: object) -> None:
        """Silences the default stderr log."""

    def _record(self) -> None:
        names = sorted(k.lower() for k in self.headers)
        inm = "inm" if "If-None-Match" in self.headers else "-"
        ua = self.headers.get("User-Agent", "")
        with LOG.open("a", encoding="utf-8") as f:
            f.write(f"GET {self.path} headers={','.join(names)} inm={inm} ua={ua}\n")

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        """Answers one GET."""
        self._record()
        parts = self.path.lstrip("/").split("/")
        if parts[0] == "slow":
            time.sleep(30)
        if parts[0] == "big":
            self.send_response(200)
            self.send_header("Content-Length", str(5 * 1024 * 1024))
            self.end_headers()
            with contextlib.suppress(OSError):
                self.wfile.write(b" " * (5 * 1024 * 1024))
            return
        path = ROOT.joinpath(*parts)
        if not path.is_file():
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = path.read_bytes()
        etag = '"' + hashlib.sha256(body).hexdigest() + '"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class Server(http.server.ThreadingHTTPServer):
    """A threaded server, so a slow answer does not block the next case."""

    daemon_threads = True


def main() -> None:
    """Binds a free loopback port, writes it to PORTFILE and serves until killed."""
    srv = Server(("127.0.0.1", 0), Handler)
    pathlib.Path(sys.argv[2]).write_text(str(srv.server_address[1]), encoding="utf-8")
    srv.serve_forever()


if __name__ == "__main__":
    main()
