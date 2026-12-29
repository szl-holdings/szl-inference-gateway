"""Exercise the real origin with a private, synthetic loopback health listener."""

import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from unittest.mock import patch

from test_catalog_deadline_profile import FixtureServer, ask, catalog, origin_proxy, running


class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.seen.append(self.path)
        try:
            for chunk, delay in self.server.parts:
                time.sleep(delay)
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass

    def log_message(self, *args):
        pass


OK = b'{"status":"ok"}'
PREFIX = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"


def frame(body=OK, *, length=None):
    size = len(body) if length is None else length
    return PREFIX + b"Content-Length: %d\r\n\r\n" % size + body


@contextmanager
def pair():
    local = FixtureServer(("127.0.0.1", catalog.LOCAL.port), Health)
    local.seen = []
    local.parts = [(frame(), 0)]
    with running(local):
        with running(origin_proxy.OriginServer(
            ("127.0.0.1", 0), origin_proxy.OriginHandler,
            backend_port=catalog.LOCAL.port, jwks_bytes=b"{}", jwks_sha256="0" * 64,
        )) as origin:
            yield local, origin


class DefaultReadinessBudget(unittest.TestCase):
    def check_hold(self, origin):
        code, data = ask(origin, "/readyz")
        self.assertEqual(code, 503)
        self.assertEqual(data["admission"]["state"], "HOLD")
        self.assertIs(data["backend_ready"], False)
        self.assertIs(data["execution_qualified"], False)

    def test_rejects_truncated_ambiguous_and_unhealthy_successes(self):
        with pair() as (local, origin):
            for raw in (
                frame(length=len(OK) + 5), frame(length=2**21),
                frame(b"invalid"), frame(b'{"error":"down"}'),
                frame(b'{"status":"loading"}'), frame(b'{"status":"no","status":"ok"}'),
                frame().replace(b"application/json", b"text/plain"),
                PREFIX + b"Content-Length: 15\r\nContent-Length: 15\r\n\r\n" + OK,
                PREFIX + b"Content-Length: 15\r\nTransfer-Encoding: chunked\r\n\r\nf\r\n" + OK + b"\r\n0\r\n\r\n",
            ):
                with self.subTest(raw=raw):
                    local.parts = [(raw, 0)]
                    self.check_hold(origin)
            self.assertEqual(local.seen, ["/health"] * 9)

    def test_valid_health_fixed_or_chunked(self):
        with pair() as (local, origin):
            for raw in (frame(), PREFIX + b"Transfer-Encoding: chunked\r\n\r\nf\r\n" + OK + b"\r\n0\r\n\r\n"):
                local.parts = [(raw, 0)]
                code, data = ask(origin, "/readyz")
                self.assertEqual(code, 200)
                self.assertIs(data["backend_ready"], True)
                self.assertIs(data["execution_qualified"], False)

    def test_trickling_headers_and_body_share_the_same_deadline(self):
        with pair() as (local, origin), patch.object(catalog, "CATALOG_BUDGET_SECONDS", 0.18):
            for start in (9, -len(OK)):
                raw = frame()
                local.parts = [(raw[:start], 0)] + [(bytes([b]), 0.05) for b in raw[start:]]
                then = time.monotonic()
                self.check_hold(origin)
                self.assertLess(time.monotonic() - then, 0.65)
            local.parts = [(frame(), 0)]
            self.assertEqual(ask(origin, "/readyz")[0], 200)
            self.assertEqual(local.seen, ["/health"] * 3)

    def test_saturation_denies_without_dial_but_liveness_still_works(self):
        with pair() as (local, origin):
            for _ in range(catalog.MAX_ACTIVE_CATALOG_OPERATIONS):
                self.assertTrue(origin.health_slots.acquire(blocking=False))
                self.addCleanup(origin.health_slots.release)
            self.check_hold(origin)
            self.assertEqual(ask(origin, "/livez")[0], 200)
            self.assertEqual(local.seen, [])
