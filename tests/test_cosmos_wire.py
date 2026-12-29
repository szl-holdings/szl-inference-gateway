"""Exercise the real payment gate against a temporary loopback Cosmos double."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from pathlib import Path
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from szl_inference_gateway.cosmos_profile import COSMOS_MODEL_ID, COSMOS_MODEL_SHA, COSMOS_ROUTE
from szl_inference_gateway.cosmos_wire import parse_request, checked_response

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipe"))
import origin_proxy
from origin_binding_helper import sign_binding

PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
INPUT = dict(image_b64=PNG, prompt="Describe this pixel", max_new_tokens=16)
OUTPUT = dict(model=COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA, answer="A black pixel.", fallback=False)


def raw(value):
    return json.dumps(value).encode()


@pytest.mark.parametrize("changes", [
    {"max_new_tokens": n} for n in (-1, 0, True, 49, 3.5, "12")
] + [{"prompt": ""}, {"prompt": "a" * 1025}, {"prompt": " a"}, {"prompt": "\ud800"},
     {"image_b64": "https://example.org"}, {"image_b64": "Zm9v"}, {"image_b64": False},
     {"model": "other"}, {"image_b64": base64.b64encode(b"\xff\xd8\xff" + b"x"*655360).decode()}])
def test_bad_request(changes):
    with pytest.raises(ValueError):
        parse_request(raw(INPUT | changes))


@pytest.mark.parametrize("changes", [
    {"model": "other"}, {"revision": "main"}, {"fallback": True}, {"fallback": 0},
    {"answer": " "}, {"answer": "a"*4097}, {"error": "private log"},
])
def test_bad_output(changes):
    with pytest.raises(ValueError):
        checked_response(raw(OUTPUT | changes))


def test_duplicate_keys_refused():
    with pytest.raises(ValueError):
        parse_request(b'{"prompt":"other",' + raw(INPUT)[1:])
    with pytest.raises(ValueError):
        checked_response(b'{"fallback":true,' + raw(OUTPUT)[1:])


class Worker(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.calls.append((self.path, self.headers.get("Payment-Context"),
                                  json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
        if getattr(self.server, "hold_first", False) and len(self.server.calls) == 1:
            self.server.entered.set()
            if not self.server.release.wait(timeout=8):
                self.send_error(503)
                return
        payload = raw(self.server.reply)
        self.send_response(200)
        for value in self.server.content_types:
            self.send_header("Content-Type", value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *_args):
        pass


@pytest.fixture
def generation_pair():
    signing = Ed25519PrivateKey.generate()
    public = base64.urlsafe_b64encode(signing.public_key().public_bytes_raw()).decode().rstrip("=")
    jwks = raw({"keys": [dict(kty="OKP", crv="Ed25519", use="sig", alg="EdDSA", kid="fixture", x=public)]})
    def issue(route=COSMOS_ROUTE, age=1):
        now = int(time.time())
        claims = dict(iat=now-age, nbf=now-age, exp=now+100, scheme="exact",
                      amount="20000", aud="https://inference.a-11-oy.com"+route)
        return jwt.encode(claims, signing, algorithm="EdDSA", headers={"kid": "fixture"})

    with ThreadingHTTPServer(("127.0.0.1", 0), Worker) as worker, origin_proxy.OriginServer(
        ("127.0.0.1", 0), origin_proxy.OriginHandler, backend_port=11435,
        jwks_bytes=jwks, jwks_sha256=hashlib.sha256(jwks).hexdigest(),
        cosmos_backend_port=worker.server_port,
    ) as proxy:
        worker.calls = []
        worker.reply = OUTPUT
        worker.content_types = ("application/json",)
        def ask(token, data=INPUT, route=COSMOS_ROUTE, timeout=3):
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=timeout)
            try:
                headers = {"Payment-Context": token, "Content-Type": "application/json", "Connection": "close"}
                if token:
                    headers = sign_binding(headers, path=route, body=raw(data))
                conn.request("POST", route, raw(data), headers)
                # The body can arrive before slot release. Keep a duplicate
                # descriptor to observe the server closing after handler exit.
                with conn.sock.dup() as sock:
                    sock.settimeout(timeout)
                    response = conn.getresponse()
                    result = json.loads(response.read())
                    assert sock.recv(1) == b""
                    return response.status, result
            finally:
                conn.close()

        for server in (worker, proxy):
            threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield worker, proxy, issue, ask
        finally:
            proxy.shutdown()
            worker.shutdown()


def test_authenticated_generation_and_replay(generation_pair):
    worker, _, issue, ask = generation_pair
    assert ask("")[0] == 403
    assert ask(issue("/v1/chat/completions"))[0] == 403
    assert ask(issue(age=2), INPUT | {"max_new_tokens": 49})[0] == 400
    assert worker.calls == []
    token = issue()
    assert ask(token) == (200, OUTPUT)
    assert ask(token)[0] == 403
    assert worker.calls == [("/generate", None, INPUT)]
    worker.reply = OUTPUT | {"fallback": True, "answer": "sensitive upstream data"}
    status, body = ask(issue(age=3))
    assert status == 502 and "sensitive" not in str(body)
    worker.reply = OUTPUT
    for age, types in enumerate(((), ("text/plain",), ("application/json", "text/plain")), start=4):
        worker.content_types = types
        status, body = ask(issue(age=age))
        assert status == 502 and body["admission"]["reason"] == "COSMOS_RESPONSE_UNVERIFIED"
        assert OUTPUT["answer"] not in str(body)
    worker.content_types = ("application/json; charset=utf-8",)
    assert ask(issue(age=7)) == (200, OUTPUT)


def test_busy_cosmos_preserves_context_and_isolates_text(generation_pair):
    worker, proxy, issue, ask = generation_pair
    worker.entered = threading.Event()
    worker.release = threading.Event()
    worker.hold_first = True
    first, waiting = issue(age=1), issue(age=2)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(ask, first, timeout=12)
        try:
            assert worker.entered.wait(timeout=3)
            status, result = ask(waiting)
            assert (status, result) == (
                503, {"admission": {"state": "HOLD", "reason": "COSMOS_ORIGIN_BUSY"}}
            )
            assert len(worker.calls) == 1
            # Text still reaches its own authorization gate.
            assert ask("", route="/v1/chat/completions")[0] == 403
            conn = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=3)
            try:
                conn.request("GET", "/livez")
                assert conn.getresponse().status == 200
            finally:
                conn.close()
        finally:
            worker.release.set()
        assert pending.result(timeout=3) == (200, OUTPUT)
    assert ask(first)[0] == 403
    assert ask(waiting) == (200, OUTPUT)
    assert ask(waiting)[0] == 403
    assert len(worker.calls) == 2


@pytest.mark.parametrize("status", [200, 503])
def test_client_disconnect_does_not_send_twice(status, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    handler = object.__new__(origin_proxy.OriginHandler)
    handler.path = COSMOS_ROUTE
    handler.headers = {"Content-Type": "application/json"}
    handler.server = SimpleNamespace(
        cosmos_slot=threading.BoundedSemaphore(1),
        ollama_catalog=None,
        cosmos_pin=origin_proxy.PinnedOrigin("http", "127.0.0.1", 11437),
    )
    handler._read_post_body = lambda: raw(INPUT)
    handler._paid_post = lambda path, body: handler._backend("POST", path, body)
    handler._send = Mock(side_effect=BrokenPipeError())
    backend = Mock()
    response = backend.getresponse.return_value
    response.status = status
    response.headers.get_all.return_value = ["application/json"]
    response.read.return_value = raw(OUTPUT)
    monkeypatch.setattr(origin_proxy.http.client, "HTTPConnection", Mock(return_value=backend))
    with pytest.raises(BrokenPipeError):
        handler.do_POST()
    handler._send.assert_called_once()
    assert handler._send.call_args.args[0] == status
    backend.close.assert_called_once()
    assert handler.server.cosmos_slot.acquire(blocking=False)
    handler.server.cosmos_slot.release()


def test_exception_releases_cosmos_capacity():
    from types import SimpleNamespace
    from unittest.mock import Mock

    handler = object.__new__(origin_proxy.OriginHandler)
    handler.path = COSMOS_ROUTE
    handler.server = SimpleNamespace(cosmos_slot=threading.BoundedSemaphore(1))
    handler._read_post_body = lambda: raw(INPUT)
    handler._paid_post = Mock(side_effect=[OSError("client detached"), None])
    with pytest.raises(OSError):
        handler.do_POST()
    handler.do_POST()
    assert handler._paid_post.call_count == 2


@pytest.mark.parametrize("port", [True, "11436", 1023, 65536, 11434, 11435])
def test_cosmos_rejects_invalid_or_colliding_port_before_bind(monkeypatch, port):
    def unexpected_bind(*args, **kwargs):
        pytest.fail("invalid configuration reached socket creation")

    monkeypatch.setattr(ThreadingHTTPServer, "__init__", unexpected_bind)
    with pytest.raises(origin_proxy.OriginConfigError, match="COSMOS_BACKEND_PORT_INVALID"):
        origin_proxy.OriginServer(
            ("127.0.0.1", 11434), origin_proxy.OriginHandler, backend_port=11435,
            jwks_bytes=b"", jwks_sha256="", cosmos_backend_port=port,
        )
