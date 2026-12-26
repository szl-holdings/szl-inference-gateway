"""Offline regression suite for catalog profiles and absolute metadata deadlines."""
import base64
import hashlib
import os
import tempfile
import http.client
import json
import sys
import threading
import time
import unittest
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "recipe"))

from szl_inference_gateway import ollama_catalog as catalog
from szl_inference_gateway.origin_allowlist import OriginConfigError
import origin_proxy
from origin_binding_helper import sign_binding
import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def pins(profile=catalog.MIXED):
    return {
        name: hashlib.sha256(name.encode()).hexdigest()
        for name, backend in catalog.PLACEMENT.items()
        if profile == catalog.MIXED or backend == catalog.LOCAL
    }


def tags(backend):
    rows = [
        {"name": name, "model": name, "digest": digest,
         "modified_at": "2026-12-01T00:00:00Z"}
        for name, digest in pins().items() if catalog.PLACEMENT[name] == backend
    ]
    if backend == catalog.CLOUD:
        for row in rows:
            row.update(remote_host="https://ollama.com", remote_model=row["name"].removesuffix(":cloud"))
    return rows


class FixtureServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FixtureHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.seen.append((self.command, self.path))
        if self.server.delay:
            self.server.stopping.wait(self.server.delay)
        body = json.dumps({"models": self.server.rows}).encode()
        try:
            if self.server.framing == "chunked":
                self.wfile.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                 b"Transfer-Encoding: chunked\r\n\r\n")
                for offset in range(0, len(body), 127):
                    part = body[offset:offset + 127]
                    self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                self.wfile.write(b"0\r\n\r\n")
                return
            if self.server.framing == "oversize":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(catalog.TAGS_LIMIT + 1))
                self.end_headers()
                return
            if self.server.framing == "truncated":
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body) + 10))
                self.end_headers()
                self.wfile.write(body)
                return
            if self.server.drip_header:
                self.wfile.write(b"HTTP/1.1 200 OK\r\n")
                self.wfile.flush()
                for chunk in (b"Content-Type: ", b"application/", b"json\r\n",
                              b"Content-Length: ", str(len(body)).encode(), b"\r\n\r\n"):
                    if self.server.stopping.wait(0.08):
                        return
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
            if self.server.drip_body:
                for byte in body:
                    if self.server.stopping.wait(0.04):
                        return
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
            else:
                self.wfile.write(body)
        except OSError:
            pass

    def do_POST(self):
        # This backend returns a synthetic constant, not model inference.
        self.server.seen.append((self.command, self.path))
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        body = b'{"fixture":true}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        if hasattr(server, "stopping"):
            server.stopping.set()
        server.shutdown()
        server.server_close()
        thread.join()


def backend(pin, *, delay=0, drip_header=False, drip_body=False, framing=None):
    server = FixtureServer(("127.0.0.1", pin.port), FixtureHandler)
    server.rows, server.seen = tags(pin), []
    server.delay, server.drip_header, server.drip_body = delay, drip_header, drip_body
    server.stopping = threading.Event()
    server.framing = framing
    return server


def ask(server, path, *, method="GET", body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=6)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


class DeadlineProfileTests(unittest.TestCase):
    def test_profile_requires_exact_pins(self):
        self.assertEqual(len(catalog.OllamaCatalog(pins(), profile=catalog.MIXED).pins), 8)
        local = pins(catalog.BLACKWELL_LOCAL_ONLY)
        self.assertEqual(len(catalog.OllamaCatalog(local, profile=catalog.BLACKWELL_LOCAL_ONLY).pins), 6)
        for profile, invalid in (
            (catalog.MIXED, local),
            (catalog.BLACKWELL_LOCAL_ONLY, pins()),
            (catalog.BLACKWELL_LOCAL_ONLY, dict.fromkeys(local, "0" * 64)),
            ("unknown", local),
        ):
            with self.subTest(profile=profile), self.assertRaises(OriginConfigError):
                catalog.OllamaCatalog(invalid, profile=profile)

    def test_mixed_two_slow_healthy_backends_use_concurrent_budget(self):
        profile = catalog.OllamaCatalog(pins())
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL, delay=2.6)))
            cloud = stack.enter_context(running(backend(catalog.CLOUD, delay=2.6)))
            start = time.monotonic()
            observed = profile.models()
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 4.0)
            self.assertEqual(len(observed["data"]), 8)
            self.assertEqual(local.seen, [("GET", "/api/tags")])
            self.assertEqual(cloud.seen, [("GET", "/api/tags")])

    def test_local_profile_never_calls_cloud_and_rejects_cloud_chat(self):
        local_profile = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                               profile=catalog.BLACKWELL_LOCAL_ONLY)
        with running(backend(catalog.LOCAL)) as local:
            # Loudly fail any attempted cloud lookup without a real listener.
            original = catalog._tags
            def only_local(pin, deadline):
                self.assertEqual(pin, catalog.LOCAL)
                return original(pin, deadline)
            with patch.object(catalog, "_tags", side_effect=only_local):
                self.assertEqual(len(local_profile.models()["data"]), 6)
                self.assertEqual(local_profile.chat_origin(b'{"model":"llama3.1:8b"}'), catalog.LOCAL)
                for name in ("kimi-k3.1-pro:cloud", "nemotron-3.5-super:cloud"):
                    with self.assertRaises(catalog.CatalogError) as info:
                        local_profile.chat_origin(json.dumps({"model": name}).encode())
                    self.assertEqual(info.exception.status, 404)
            self.assertEqual(local.seen, [("GET", "/api/tags")] * 2)

    def test_mixed_catalog_cannot_be_partial(self):
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL)))
            cloud = stack.enter_context(running(backend(catalog.CLOUD)))
            cloud.rows = []
            with self.assertRaises(catalog.CatalogError):
                catalog.OllamaCatalog(pins()).models()
            self.assertTrue(local.seen)
            self.assertTrue(cloud.seen)

    def test_mixed_unavailable_cloud_does_not_hide_local_profile(self):
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL)))
            cloud = stack.enter_context(running(backend(catalog.CLOUD, delay=0.8)))
            with patch.object(catalog, "CATALOG_BUDGET_SECONDS", 0.25):
                with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_DEADLINE"):
                    catalog.OllamaCatalog(pins()).models()
                seen_before = len(cloud.seen)
                self.assertEqual(len(catalog.OllamaCatalog(
                    pins(catalog.BLACKWELL_LOCAL_ONLY), profile=catalog.BLACKWELL_LOCAL_ONLY
                ).models()["data"]), 6)
                self.assertEqual(len(cloud.seen), seen_before)

    def test_absolute_deadline_applies_to_trickling_headers_and_body(self):
        for options in ({"drip_header": True}, {"drip_body": True}):
            with self.subTest(options=options), running(backend(catalog.LOCAL, **options)):
                start = time.monotonic()
                with patch.object(catalog, "CATALOG_BUDGET_SECONDS", 0.22):
                    with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_DEADLINE"):
                        catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                            profile=catalog.BLACKWELL_LOCAL_ONLY).models()
                self.assertLess(time.monotonic() - start, 1.0)

    def test_chunked_catalog_and_body_bounds(self):
        profile = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                         profile=catalog.BLACKWELL_LOCAL_ONLY)
        with running(backend(catalog.LOCAL, framing="chunked")):
            self.assertEqual(len(profile.models()["data"]), 6)
        for framing in ("oversize", "truncated"):
            with self.subTest(framing=framing), running(backend(catalog.LOCAL, framing=framing)):
                with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_UNAVAILABLE"):
                    profile.models()

    def test_late_validation_is_rejected_and_slots_released(self):
        local = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                      profile=catalog.BLACKWELL_LOCAL_ONLY)
        def late(pin, deadline):
            time.sleep(0.06)
            return tags(pin)
        with patch.object(catalog, "CATALOG_BUDGET_SECONDS", 0.02), patch.object(catalog, "_tags", side_effect=late):
            with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_DEADLINE"):
                local.models()
        with patch.object(catalog, "_tags", side_effect=lambda pin, deadline: tags(pin)):
            self.assertEqual(len(local.models()["data"]), 6)

    def test_busy_catalog_fails_before_transport(self):
        profile = catalog.OllamaCatalog(pins())
        for _ in range(catalog.MAX_ACTIVE_CATALOG_OPERATIONS):
            self.assertTrue(profile._slots.acquire(blocking=False))
        try:
            with patch.object(catalog, "_tags", side_effect=AssertionError("unexpected network")):
                with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_BUSY"):
                    profile.models()
                with self.assertRaisesRegex(catalog.CatalogError, "OLLAMA_CATALOG_BUSY"):
                    profile.chat_origin(b'{"model":"llama3.1:8b"}')
        finally:
            for _ in range(catalog.MAX_ACTIVE_CATALOG_OPERATIONS):
                profile._slots.release()

    def test_overload_refusals_advertise_retry_after(self):
        profile = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                         profile=catalog.BLACKWELL_LOCAL_ONLY)
        def headers_for(path, method="GET", body=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", origin.server_address[1], timeout=6)
            try:
                conn.request(method, path, body=body, headers=headers or {})
                response = conn.getresponse()
                response.read()
                return response.status, response.getheader("Retry-After")
            finally:
                conn.close()
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL)))
            origin = stack.enter_context(running(origin_proxy.OriginServer(
                ("127.0.0.1", 0), origin_proxy.OriginHandler,
                backend_port=catalog.LOCAL.port, jwks_bytes=b"{}", jwks_sha256="0" * 64,
                ollama_catalog=profile,
            )))
            self.assertEqual(headers_for("/readyz"), (200, None))
            local.rows = []
            self.assertEqual(headers_for("/readyz"), (503, "1"))
            self.assertEqual(headers_for("/v1/models"), (503, "1"))
            self.assertEqual(headers_for("/health"), (503, "1"))
            self.assertEqual(headers_for("/v1/chat/completions", method="POST",
                                         body=b'{"model":"llama3.1:8b"}'), (403, None))

    def test_origin_readiness_and_liveness_are_distinct(self):
        profile = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                         profile=catalog.BLACKWELL_LOCAL_ONLY)
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL)))
            origin = stack.enter_context(running(origin_proxy.OriginServer(
                ("127.0.0.1", 0), origin_proxy.OriginHandler,
                backend_port=catalog.LOCAL.port, jwks_bytes=b"{}", jwks_sha256="0" * 64,
                ollama_catalog=profile,
            )))
            self.assertEqual(ask(origin, "/livez"), (200, {"status": "ok", "scope": "process_only"}))
            self.assertFalse(local.seen)
            self.assertEqual(ask(origin, "/health"), (200, {"status": "ok"}))
            status, ready = ask(origin, "/readyz")
            self.assertEqual(status, 200)
            self.assertEqual(ready["scope"], "catalog_metadata_only")
            self.assertFalse(ready["execution_qualified"])
            self.assertEqual(ready["profile"], catalog.BLACKWELL_LOCAL_ONLY)
            self.assertEqual(ready["model_count"], 6)
            # Unpaid request must still be rejected prior to reading catalog.
            before = list(local.seen)
            self.assertEqual(ask(origin, "/v1/chat/completions", method="POST",
                                 body=b'{"model":"llama3.1:8b"}')[0], 403)
            self.assertEqual(local.seen, before)
            local.rows = []
            self.assertEqual(ask(origin, "/health")[0], 503)
            status, ready = ask(origin, "/readyz")
            self.assertEqual(status, 503)
            self.assertFalse(ready["catalog_ready"])
            self.assertFalse(ready["execution_qualified"])
            self.assertEqual(ready["profile"], catalog.BLACKWELL_LOCAL_ONLY)
            self.assertEqual(ask(origin, "/v1/models")[0], 503)
            before = list(local.seen)
            self.assertEqual(ask(origin, "/livez")[0], 200)
            self.assertEqual(local.seen, before)

    def test_explicit_profile_cli_selection_and_default_compatibility(self):
        local = pins(catalog.BLACKWELL_LOCAL_ONLY)
        with tempfile.TemporaryDirectory() as folder:
            pin_file = Path(folder) / "pins.json"
            key_file = Path(folder) / "keys.json"
            key_file.write_bytes(b"{}")
            env = {
                "ORIGIN_BACKEND_PORT": str(catalog.LOCAL.port),
                "PAYMENT_CONTEXT_JWKS_FILE": str(key_file),
                "PAYMENT_CONTEXT_JWKS_SHA256": "0" * 64,
            }
            def invoke(profile, data, pass_file=True):
                pin_file.write_text(json.dumps(data))
                argv = ["origin_proxy.py"]
                if pass_file:
                    argv += ["--ollama-catalog", str(pin_file)]
                if profile:
                    argv += ["--ollama-profile", profile]
                with patch.dict(os.environ, env, clear=True), patch.object(
                    sys, "argv", argv
                ), patch.object(origin_proxy, "OriginServer") as factory:
                    origin_proxy.main()
                    factory.return_value.serve_forever.assert_called_once()
                    return factory.call_args.kwargs["ollama_catalog"]
            self.assertIsNone(invoke(None, {}, pass_file=False))
            self.assertEqual(invoke(None, pins()).profile, catalog.MIXED)
            self.assertEqual(invoke(catalog.BLACKWELL_LOCAL_ONLY, local).profile,
                             catalog.BLACKWELL_LOCAL_ONLY)
            with self.assertRaisesRegex(SystemExit, "OLLAMA_CATALOG_PINS_INVALID"):
                invoke(None, local)
            with self.assertRaisesRegex(SystemExit, "OLLAMA_CATALOG_PROFILE_REQUIRES_PINS"):
                invoke(catalog.BLACKWELL_LOCAL_ONLY, local, pass_file=False)

    def test_synthetic_authorization_replay_and_local_chat_scope(self):
        # Ephemeral fixture signer; never a real payment or inference.
        private = Ed25519PrivateKey.generate()
        pub = private.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw
        )
        jwks = json.dumps({"keys": [{
            "kty": "OKP", "crv": "Ed25519", "use": "sig", "alg": "EdDSA",
            "kid": "fixture", "x": base64.urlsafe_b64encode(pub).rstrip(b"=").decode(),
        }]}).encode()
        def signed(amount="20000"):
            now = int(time.time())
            return {"Payment-Context": jwt.encode({
                "iat": now - 10, "nbf": now - 10, "exp": now + 100,
                "aud": "https://inference.a-11-oy.com/v1/chat/completions",
                "scheme": "exact", "amount": amount,
            }, private, algorithm="EdDSA", headers={"kid": "fixture"})}
        profile = catalog.OllamaCatalog(pins(catalog.BLACKWELL_LOCAL_ONLY),
                                         profile=catalog.BLACKWELL_LOCAL_ONLY)
        with ExitStack() as stack:
            local = stack.enter_context(running(backend(catalog.LOCAL)))
            cloud = stack.enter_context(running(backend(catalog.CLOUD)))
            origin = stack.enter_context(running(origin_proxy.OriginServer(
                ("127.0.0.1", 0), origin_proxy.OriginHandler,
                backend_port=catalog.LOCAL.port, jwks_bytes=jwks,
                jwks_sha256=hashlib.sha256(jwks).hexdigest(), ollama_catalog=profile,
            )))
            path = "/v1/chat/completions"
            body = b'{"model":"llama3.1:8b"}'
            self.assertEqual(ask(origin, path, method="POST", body=body)[0], 403)
            self.assertFalse(local.seen)
            headers = sign_binding(signed(), path=path, body=body)
            self.assertEqual(ask(origin, path, method="POST", body=body, headers=headers),
                             (200, {"fixture": True}))
            self.assertEqual(ask(origin, path, method="POST", body=body, headers=headers)[0], 403)
            self.assertEqual(local.seen, [("GET", "/api/tags"), ("POST", path)])
            # Distinct fixture token (different iat), not reused signed context.
            now = int(time.time())
            other = {"Payment-Context": jwt.encode({
                "iat": now - 11, "nbf": now - 11, "exp": now + 99,
                "aud": "https://inference.a-11-oy.com/v1/chat/completions",
                "scheme": "exact", "amount": "20000",
            }, private, algorithm="EdDSA", headers={"kid": "fixture"})}
            self.assertEqual(ask(origin, path, method="POST",
                                 body=b'{"model":"nemotron-3.5-super:cloud"}',
                                 headers=sign_binding(other, path=path, body=b'{"model":"nemotron-3.5-super:cloud"}'))[0], 404)
            self.assertEqual(local.seen, [("GET", "/api/tags"), ("POST", path)])
            self.assertFalse(cloud.seen)


if __name__ == "__main__":
    unittest.main()
