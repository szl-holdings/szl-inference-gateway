"""Default (single-backend) origin mode exposes process liveness and backend readiness.

/livez is process-only and must not dial the backend. /readyz probes only the
pinned loopback /health and never reports execution qualification. Catalog mode
keeps its existing catalog-metadata readiness contract.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recipe"))
sys.path.insert(0, str(ROOT / "src"))

import origin_proxy


class _Backend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self.server.seen.append(self.path)
        raw = self.server.body
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args) -> None:
        return


class _ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


@pytest.fixture()
def default_proxy():
    backend = _ReuseServer(("127.0.0.1", 11435), _Backend)
    backend.seen = []
    backend.status = 200
    backend.body = b'{"status":"ok"}'
    proxy = origin_proxy.OriginServer(
        ("127.0.0.1", 0),
        origin_proxy.OriginHandler,
        backend_port=11435,
        jwks_bytes=b"{}",
        jwks_sha256="0" * 64,
    )
    threads = [
        threading.Thread(target=backend.serve_forever, daemon=True),
        threading.Thread(target=proxy.serve_forever, daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        yield proxy, backend
    finally:
        proxy.shutdown()
        proxy.server_close()
        try:
            backend.shutdown()
            backend.server_close()
        except OSError:
            pass


def _get(port: int, target: str) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", target, headers={"Connection": "close"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_default_livez_is_process_only_and_does_not_dial_backend(default_proxy) -> None:
    proxy, backend = default_proxy
    status, body = _get(proxy.server_address[1], "/livez")
    assert status == 200
    assert json.loads(body) == {"status": "ok", "scope": "process_only"}
    assert backend.seen == []


def test_default_readyz_reports_backend_health_without_execution_claim(default_proxy) -> None:
    proxy, backend = default_proxy
    status, body = _get(proxy.server_address[1], "/readyz")
    assert status == 200
    assert json.loads(body) == {
        "status": "ok",
        "scope": "backend_health_only",
        "backend_ready": True,
        "execution_qualified": False,
    }
    assert backend.seen == ["/health"]


def test_default_readyz_fails_closed_when_backend_is_not_ready(default_proxy) -> None:
    proxy, backend = default_proxy
    backend.status = 503
    backend.body = b'{"error":"model_unavailable"}'
    status, body = _get(proxy.server_address[1], "/readyz")
    payload = json.loads(body)
    assert status == 503
    assert payload["status"] == "not_ready"
    assert payload["backend_ready"] is False
    assert payload["execution_qualified"] is False
    assert payload["admission"] == {"state": "HOLD", "reason": "BACKEND_NOT_READY"}


def test_default_readyz_fails_closed_when_backend_is_down(default_proxy) -> None:
    proxy, backend = default_proxy
    backend.shutdown()
    backend.server_close()
    status, body = _get(proxy.server_address[1], "/readyz")
    payload = json.loads(body)
    assert status == 503
    assert payload["backend_ready"] is False
    assert payload["execution_qualified"] is False
    assert payload["admission"]["state"] == "HOLD"
    status, body = _get(proxy.server_address[1], "/livez")
    assert status == 200
    assert json.loads(body)["scope"] == "process_only"


def test_probe_routes_reject_query_and_traversal_variants(default_proxy) -> None:
    proxy, backend = default_proxy
    for target in ("/livez?x=1", "/readyz/../admin", "/readyz?next=http://169.254.169.254/"):
        status, body = _get(proxy.server_address[1], target)
        assert status == 404
        assert b"ROUTE_NOT_EXPOSED" in body
    assert backend.seen == []
