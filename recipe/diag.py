"""Return a public-safe error while the loopback model backend is unavailable."""
from __future__ import annotations

import http.server
import os
from http import HTTPStatus


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b'{"error":"model_unavailable"}'
        self.send_response(HTTPStatus.SERVICE_UNAVAILABLE)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def main() -> None:
    try:
        http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ.get("ORIGIN_BACKEND_PORT", "11435"))), Handler).serve_forever()
    except OSError:
        pass


if __name__ == "__main__":
    main()
