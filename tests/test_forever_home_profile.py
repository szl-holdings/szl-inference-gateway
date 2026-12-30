"""The forever-home profile serves one pinned model from one constant address.

The profile never widens the default origin: without it, port 28300 stays
refused. Paid chat stays denied when no payment keys are configured.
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
from szl_inference_gateway.origin_allowlist import (
    FOREVER_HOME,
    FOREVER_HOME_MODEL,
    OriginConfigError,
    PinnedOrigin,
    resolve_pinned_origin,
)

RECIPE = ROOT / "recipe" / "entrypoint.sh"
PROFILE = "forever-home"


class _Backend(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _reply(self) -> None:
        self.server.seen.append((self.command, self.path))
        status, body = self.server.replies.get(self.path, (404, b"{}"))
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _reply

    def log_message(self, *args) -> None:
        return


class _ReuseServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _models(*names: str) -> bytes:
    rows = [{"id": name, "object": "model", "meta": {"n_params": 1}, "path": "/private/file.gguf"} for name in names]
    companion = [{"name": name, "model": name} for name in names]
    return json.dumps({"object": "list", "models": companion, "data": rows}).encode()


def _server(**overrides) -> origin_proxy.OriginServer:
    options = {"backend_port": None, "jwks_bytes": b"", "jwks_sha256": "0" * 64, "profile": PROFILE}
    return origin_proxy.OriginServer(("127.0.0.1", 0), origin_proxy.OriginHandler, **{**options, **overrides})


@pytest.fixture()
def running():
    backend = _ReuseServer((FOREVER_HOME.host, FOREVER_HOME.port), _Backend)
    backend.seen = []
    backend.replies = {"/health": (200, b'{"status":"ok"}'), "/v1/models": (200, _models(FOREVER_HOME_MODEL))}
    proxy = _server()
    backend.proxy = proxy
    for server in (backend, proxy):
        threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield proxy.server_address[1], backend
    finally:
        for server in (proxy, backend):
            server.shutdown()
            server.server_close()


def _call(port: int, method: str, target: str, body: bytes | None = None) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        headers = {"Connection": "close"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        conn.request(method, target, body=body, headers=headers)
        response = conn.getresponse()
        return response.status, json.loads(response.read())
    finally:
        conn.close()


def test_profile_selects_one_constant_origin() -> None:
    assert FOREVER_HOME == PinnedOrigin(scheme="http", host="127.0.0.1", port=28300)
    assert resolve_pinned_origin(PROFILE, entrypoint=RECIPE) == FOREVER_HOME
    assert resolve_pinned_origin(PROFILE, 28300, env_port="28300", entrypoint=RECIPE) == FOREVER_HOME


@pytest.mark.parametrize(("port", "env_port"), [(11435, None), (None, "11435"), (28300, "11435"), (28301, None)])
def test_profile_refuses_every_other_port(port, env_port) -> None:
    with pytest.raises(OriginConfigError, match="^ORIGIN_BACKEND_PORT_NOT_ALLOWED$"):
        resolve_pinned_origin(PROFILE, port, env_port=env_port, entrypoint=RECIPE)


def test_default_origin_is_unchanged() -> None:
    assert resolve_pinned_origin(None, 11435, entrypoint=RECIPE).port == 11435
    with pytest.raises(OriginConfigError, match="^ORIGIN_BACKEND_PORT_NOT_ALLOWED$"):
        resolve_pinned_origin(None, 28300, entrypoint=RECIPE)


@pytest.mark.parametrize("name", ["", "Forever-Home", "forever-home ", "blackwell"])
def test_unknown_profile_is_refused(name) -> None:
    with pytest.raises(OriginConfigError, match="^ORIGIN_PROFILE_INVALID$"):
        resolve_pinned_origin(name, entrypoint=RECIPE)


@pytest.mark.parametrize("extra", [{"cosmos_backend_port": 18080}, {"ollama_catalog": object()}])
def test_profile_cannot_be_combined_with_another_backend(extra) -> None:
    with pytest.raises(OriginConfigError, match="^ORIGIN_PROFILE_CONFLICT$"):
        _server(**extra)


def test_ready_and_models_publish_only_the_pinned_name(running) -> None:
    port, backend = running
    status, body = _call(port, "GET", "/readyz")
    assert (status, body["backend_ready"], body["execution_qualified"]) == (200, True, False)
    assert _call(port, "GET", "/v1/models") == (
        200, {"object": "list", "data": [{"id": FOREVER_HOME_MODEL, "object": "model"}]},
    )
    assert backend.seen == [("GET", "/health"), ("GET", "/v1/models"), ("GET", "/v1/models")]


@pytest.mark.parametrize("reply", [
    (200, _models("another-model")),
    (200, _models(FOREVER_HOME_MODEL, "another-model")),
    (200, _models()),
    (200, b'{"data":null}'),
    (200, b"[]"),
    (200, b"not json"),
])
def test_changed_backend_catalog_is_not_published(running, reply) -> None:
    port, backend = running
    backend.replies["/v1/models"] = reply
    status, body = _call(port, "GET", "/v1/models")
    assert status == 503
    assert body == {"admission": {"state": "HOLD", "reason": "BACKEND_MODEL_MISMATCH"}}


def test_backend_error_is_not_published(running) -> None:
    port, backend = running
    backend.replies["/v1/models"] = (500, b'{"error":"/private/file.gguf"}')
    status, body = _call(port, "GET", "/v1/models")
    assert status == 503
    assert body == {"admission": {"state": "HOLD", "reason": "BACKEND_UNAVAILABLE"}}


def test_chat_without_payment_keys_never_reaches_the_model(running) -> None:
    port, backend = running
    request = json.dumps({"model": FOREVER_HOME_MODEL, "messages": [{"role": "user", "content": "hi"}]}).encode()
    status, body = _call(port, "POST", "/v1/chat/completions", request)
    assert status == 403
    assert body["admission"]["state"] == "HOLD"
    assert backend.seen == []


def _chat(**changes):
    request = {"model": FOREVER_HOME_MODEL, "messages": [{"role": "user", "content": "hi"}],
               "max_tokens": 1}
    request.update(changes)
    return json.dumps(request).encode()


@pytest.mark.parametrize("args", [
    {}, {"max_tokens": 256, "stream": False},
    {"messages": [{"role": "assistant", "content": "hi"}] * 32},
])
def test_chat_accepts_only_bounded_text(args):
    assert origin_proxy._profile_chat(_chat(**args)) is None


@pytest.mark.parametrize("args", [
    {"model": "other"}, {"model": []}, {"max_tokens": 0}, {"max_tokens": 257},
    {"max_tokens": -1}, {"max_tokens": True}, {"max_tokens": 1.5}, {"max_tokens": "5"},
    {"temperature": 0.7}, {"n": 2}, {"stream": True}, {"stream": 0}, {"stream": None},
    {"messages": []}, {"messages": [{"role": "user", "content": "x"}] * 33},
    {"messages": [{"role": [], "content": "hi"}]},
    {"messages": [{"role": "user", "content": " "}]},
    {"messages": [{"role": "user", "content": "\ud800"}]},
    {"messages": [{"role": "user", "content": "x" * 16384}]},
])
def test_chat_rejects_unsupported_requests(args):
    with pytest.raises(ValueError):
        origin_proxy._profile_chat(_chat(**args))


@pytest.mark.parametrize("field", ["model", "messages", "max_tokens"])
def test_chat_requires_every_field(field):
    body = json.loads(_chat())
    del body[field]
    with pytest.raises(ValueError):
        origin_proxy._profile_chat(json.dumps(body).encode())


@pytest.mark.parametrize("payload", [
    b"[]", b"\xff", b'{"model":"a","model":"b"}', b'{"data":NaN}',
    b'{"data":1,"data":[]}', b'{"nested":{"id":1,"id":2}}', b"[" * 2000 + b"]" * 2000,
])
def test_profile_json_refuses_ambiguous_input(payload):
    with pytest.raises(ValueError):
        origin_proxy._profile_json(payload)


def test_profile_rejects_alternate_names():
    listing = {"data": [{"id": FOREVER_HOME_MODEL, "aliases": ["other"]}]}
    with pytest.raises(ValueError):
        origin_proxy._profile_models(json.dumps(listing).encode())


def _completion(name, content="synthetic"):
    return json.dumps({"model": name, "choices": [
        {"message": {"role": "assistant", "content": content}}]}).encode()


def test_completion_is_bound_to_one_profile():
    origin_proxy._profile_completion(_completion(FOREVER_HOME_MODEL))
    for body in (_completion("other"), b"{}", b'{"error":"upstream"}'):
        with pytest.raises(ValueError):
            origin_proxy._profile_completion(body)


@pytest.mark.parametrize("text", ["  hello\n", "你好，世界", "مرحبا", "🙂 café"])
def test_profile_completion_preserves_valid_text(text):
    raw = _completion(FOREVER_HOME_MODEL, content=text)
    origin_proxy._profile_completion(raw)


@pytest.mark.parametrize("text", ["", "   ", "\n\t", "\u2003\u00a0", "\ud800", "\udfff"])
def test_profile_completion_rejects_invalid_text(text):
    raw = _completion(FOREVER_HOME_MODEL, content=text)
    with pytest.raises(ValueError):
        origin_proxy._profile_completion(raw)


@pytest.mark.parametrize("text, expected", [("   ", 502), ("\ud800", 502), ("  café 世界\n", 200)])
def test_shared_backend_reply_is_checked_once(running, text, expected):
    _, backend = running
    path = "/v1/chat/completions"
    raw = _completion(FOREVER_HOME_MODEL, content=text)
    backend.replies[path] = (200, raw)
    handler = object.__new__(origin_proxy.OriginHandler)
    handler.server = backend.proxy
    handler.headers = {}
    captured = []
    handler._send = lambda status, payload, ct: captured.append((status, payload, ct))
    handler._backend("POST", path, _chat())
    assert backend.seen == [("POST", path)]
    (status, payload, media), = captured
    assert (status, media) == (expected, "application/json")
    if expected == 200:
        assert payload == raw
    else:
        assert json.loads(payload) == {
            "admission": {"state": "HOLD", "reason": "PROFILE_COMPLETION_UNVERIFIED"}
        }


def test_profile_busy_does_not_consume_or_forward(running):
    port, backend = running
    proxy = backend.proxy
    with proxy.profile_slot:
        status, body = _call(port, "POST", "/v1/chat/completions", _chat())
        assert (status, body["admission"]["reason"]) == (503, "PROFILE_ORIGIN_BUSY")
    # Payment is still required and a refusal must free the slot.
    assert _call(port, "POST", "/v1/chat/completions", _chat())[0] == 403
    # A complete HTTP reply can arrive before do_POST releases the slot in
    # its finally block. Wait for the release, but still fail on a leak.
    assert proxy.profile_slot.acquire(timeout=2)
    proxy.profile_slot.release()
    assert not backend.seen


def test_profile_checks_catalog_on_demand(running):
    _, backend = running
    handler = object.__new__(origin_proxy.OriginHandler)
    assert handler._profile_inventory_matches()
    backend.replies["/v1/models"] = (200, _models("changed"))
    assert not handler._profile_inventory_matches()
    backend.replies["/v1/models"] = (503, _models(FOREVER_HOME_MODEL))
    assert not handler._profile_inventory_matches()
    assert backend.seen == [("GET", "/v1/models")] * 3


def test_large_body_refused_before_backend(running):
    port, backend = running
    assert _call(port, "POST", "/v1/chat/completions", b"x" * 16385)[0] == 413
    assert not backend.seen


@pytest.mark.parametrize("reply", [
    (200, _models("changed")),
    (200, _models(FOREVER_HOME_MODEL, "another")),
    (200, _models()),
    (200, b'{"data":null}'),
    (200, b'{"data":[],"data":[]}'),
    (200, json.dumps({"data": [{"id": FOREVER_HOME_MODEL, "aliases": ["other"]}]}).encode()),
    (503, _models(FOREVER_HOME_MODEL)),
])
def test_healthy_process_with_unverified_catalog_is_not_ready(running, reply):
    port, backend = running
    backend.replies["/v1/models"] = reply
    status, result = _call(port, "GET", "/readyz")
    assert status == 503
    assert result["backend_ready"] is False
    assert result["execution_qualified"] is False
    assert result["admission"] == {"state": "HOLD", "reason": "BACKEND_MODEL_MISMATCH"}
    assert backend.seen == [("GET", "/health"), ("GET", "/v1/models")]
    # Fresh check, no stale negative or positive state.
    backend.replies["/v1/models"] = (200, _models(FOREVER_HOME_MODEL))
    status, result = _call(port, "GET", "/readyz")
    assert status == 200 and result["execution_qualified"] is False


def test_failed_health_short_circuits_inventory(running):
    port, backend = running
    backend.replies["/health"] = (503, b'{}')
    status, result = _call(port, "GET", "/readyz")
    assert status == 503
    assert result["admission"]["reason"] == "BACKEND_NOT_READY"
    assert backend.seen == [("GET", "/health")]


def test_health_and_model_probe_use_one_deadline(monkeypatch):
    from szl_inference_gateway import ollama_catalog as catalog

    calls = []

    def record(pin, deadline, **options):
        calls.append((pin, deadline))
        if len(calls) == 1:
            return {"status": "ok"}
        return {"data": [{"id": FOREVER_HOME_MODEL}]}

    monkeypatch.setattr(catalog, "_probe", record)
    catalog.check_backend_health(FOREVER_HOME)
    assert len(calls) == 2 and calls[0] == calls[1]
    calls.clear()
    catalog.check_backend_health(catalog.LOCAL)
    assert len(calls) == 1 and calls[0][0] == catalog.LOCAL


def test_dual_catalog_checks_apply_to_all_three_paths(running):
    port, backend = running
    catalog = json.loads(_models(FOREVER_HOME_MODEL))
    catalog["models"][0]["name"] = "extra"
    backend.replies["/v1/models"] = (200, json.dumps(catalog).encode())
    for path in ("/readyz", "/v1/models"):
        status, result = _call(port, "GET", path)
        assert status == 503
        assert result["admission"]["reason"] == "BACKEND_MODEL_MISMATCH"
    handler = object.__new__(origin_proxy.OriginHandler)
    assert not handler._profile_inventory_matches()
    assert all(method == "GET" for method, _ in backend.seen)


@pytest.mark.parametrize("key", ["data", "models"])
@pytest.mark.parametrize("change", [
    {"status": {"value": "loading"}}, {"status": None},
    {"status": {"value": "loaded", "failed": True}},
    {"status": {"value": "loaded", "evicted": True}},
    {"status": {"value": "loaded", "error": "failure"}},
    {"id": "other"}, {"name": "other"}, {"model": "other"},
    {"aliases": ["other"]}, {"meta": None}, {"error": "unavailable"},
])
def test_each_catalog_must_agree_and_report_no_failure(key, change):
    catalog = json.loads(_models(FOREVER_HOME_MODEL))
    catalog[key][0].update(change)
    with pytest.raises(ValueError):
        origin_proxy._profile_models(json.dumps(catalog).encode())


@pytest.mark.parametrize("companion", [
    None, {}, [], [None], [{"name": FOREVER_HOME_MODEL}],
    [{"name": FOREVER_HOME_MODEL, "model": FOREVER_HOME_MODEL}] * 2,
])
def test_optional_companion_cannot_be_partial(companion):
    catalog = json.loads(_models(FOREVER_HOME_MODEL))
    catalog["models"] = companion
    with pytest.raises(ValueError):
        origin_proxy._profile_models(json.dumps(catalog).encode())


def test_minimal_and_loaded_inventory_publish_the_same_public_fields():
    minimal = {"data": [{"id": FOREVER_HOME_MODEL}]}
    full = json.loads(_models(FOREVER_HOME_MODEL))
    for key in ("data", "models"):
        full[key][0]["status"] = {"value": "loaded", "failed": False, "evicted": False}
    assert origin_proxy._profile_models(json.dumps(minimal).encode()) == origin_proxy._profile_models(
        json.dumps(full).encode()
    )
