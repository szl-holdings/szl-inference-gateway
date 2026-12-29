"""Split origin contract tests. Only the private, fixed loopback ports are used."""

import hashlib
import http.client
import json
import threading
from contextlib import ExitStack, contextmanager

import pytest

from szl_inference_gateway import ollama_catalog as catalog
from szl_inference_gateway.origin_allowlist import OriginConfigError
from origin_binding_helper import sign_binding
from test_origin_proxy_ssrf import _Backend, _ReuseServer, _ask, _payment, origin_proxy


def pins():
    return {name: hashlib.sha256(name.encode()).hexdigest() for name in catalog.PLACEMENT}


def tags(backend):
    rows = [{"name": name, "model": name, "digest": digest, "modified_at": "2026-12-01T00:00:00Z"}
            for name, digest in pins().items() if catalog.PLACEMENT[name] == backend]
    if backend == catalog.CLOUD:
        for row in rows:
            row.update(remote_host="https://ollama.com", remote_model=row["name"].removesuffix(":cloud"))
    return rows


def test_pin_file(tmp_path):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(pins()))
    assert catalog.OllamaCatalog.load(str(path)).pins == pins()
    for bad in ("{}", "null", "{\"other\": 1}", json.dumps(dict.fromkeys(pins(), "bad")),
                "{\"model\":1,\"model\":2}", " " * 8193):
        path.write_text(bad)
        with pytest.raises(OriginConfigError):
            catalog.OllamaCatalog.load(str(path))


def test_nemotron_cutover_requires_new_cloud_tag_and_pin(monkeypatch):
    current = "nemotron-3.5-super:cloud"
    retired = "nemotron-3-ultra:cloud"
    assert {name for name, pin in catalog.PLACEMENT.items() if pin == catalog.CLOUD} == {
        "kimi-k3.1-pro:cloud", current,
    }
    stale = pins()
    stale[retired] = stale.pop(current)
    with pytest.raises(OriginConfigError, match="OLLAMA_CATALOG_PINS_INVALID"):
        catalog.OllamaCatalog(stale)

    profile = catalog.OllamaCatalog(pins())
    request = json.dumps({"model": current}).encode()
    rows = tags(catalog.CLOUD)
    target = next(row for row in rows if row["name"] == current)
    monkeypatch.setattr(catalog, "_tags", lambda pin, _deadline: rows if pin == catalog.CLOUD else tags(pin))
    assert profile.chat_origin(request) == catalog.CLOUD

    target["remote_model"] = "nemotron-3-ultra"
    with pytest.raises(catalog.CatalogError, match="OLLAMA_MODEL_ORIGIN_MISMATCH"):
        profile.chat_origin(request)
    target["remote_model"] = "nemotron-3.5-super"
    target["digest"] = "0" * 64
    with pytest.raises(catalog.CatalogError, match="OLLAMA_MODEL_PIN_UNAVAILABLE"):
        profile.chat_origin(request)
    rows.remove(target)
    with pytest.raises(catalog.CatalogError, match="OLLAMA_MODEL_PIN_UNAVAILABLE"):
        profile.models()
    with pytest.raises(catalog.CatalogError, match="OLLAMA_MODEL_PIN_UNAVAILABLE"):
        profile.chat_origin(request)


def test_advertised_catalog_must_be_complete_and_exact(monkeypatch):
    profile = catalog.OllamaCatalog(pins())
    monkeypatch.setattr(catalog, "_tags", lambda pin, _deadline: tags(pin))
    rows = profile.models()["data"]
    assert [r["id"] for r in rows] == list(catalog.PLACEMENT)
    assert all(isinstance(r["created"], int) and r["owned_by"] for r in rows)
    expected = tags(catalog.CLOUD)
    bad = [expected[1:], expected + [expected[0]],
           [dict(expected[0], digest="0" * 64), expected[1]],
           [dict(expected[0], name=expected[0]["name"].upper()), expected[1]]]
    for wrong in bad:
        monkeypatch.setattr(catalog, "_tags", lambda pin, _deadline: tags(pin) if pin == catalog.LOCAL else wrong)
        with pytest.raises(catalog.CatalogError, match="OLLAMA_MODEL_PIN_UNAVAILABLE"):
            profile.models()


@pytest.mark.parametrize("pin,fields,reason", [
    (catalog.CLOUD, {"remote_model": "other"}, "OLLAMA_MODEL_ORIGIN_MISMATCH"),
    (catalog.CLOUD, {"remote_host": ""}, "OLLAMA_MODEL_ORIGIN_MISMATCH"),
    (catalog.LOCAL, {"remote_model": "other"}, "OLLAMA_MODEL_ORIGIN_MISMATCH"),
    (catalog.LOCAL, {"modified_at": "yesterday"}, "OLLAMA_MODEL_TIMESTAMP_UNAVAILABLE"),
])
def test_source_and_creation_metadata(monkeypatch, pin, fields, reason):
    wrong = tags(pin)
    wrong[0].update(fields)
    monkeypatch.setattr(catalog, "_tags", lambda backend, _deadline: wrong if backend == pin else tags(backend))
    with pytest.raises(catalog.CatalogError, match=reason):
        catalog.OllamaCatalog(pins()).models()


@pytest.mark.parametrize("body,status", [
    (b'{"model":"nemotron-3-ultra:cloud"}', 404),
    (b'{"model":"nemotron-3.5-super"}', 404),
    (b"{}", 404), (b'{"model":"other"}', 404), (b"[]", 400),
    (b'{"model":"llama3.1:8b","MODEL":"other"}', 400),
    (b'{"model":"llama3.1:8b","model":"other"}', 400),
])
def test_request_target_rejected_without_backend_calls(monkeypatch, body, status):
    monkeypatch.setattr(catalog, "_tags", lambda _pin, _deadline: pytest.fail("unexpected request"))
    with pytest.raises(catalog.CatalogError) as info:
        catalog.OllamaCatalog(pins()).chat_origin(body)
    assert info.value.status == status


class Ollama(_Backend):
    def _respond(self):
        if self.command == "GET" and self.path == "/api/tags":
            self.server.body = json.dumps({"models": self.server.rows}).encode()
        else:
            self.server.body = b'{"object":"chat.completion"}'
        super()._respond()


@contextmanager
def running(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize("name", list(catalog.PLACEMENT))
def test_paid_route_uses_only_declared_backend(name):
    token, jwks, jwks_digest = _payment()
    profile = catalog.OllamaCatalog(pins())
    with ExitStack() as stack:
        servers = {}
        for pin in (catalog.LOCAL, catalog.CLOUD):
            backend = _ReuseServer(("127.0.0.1", pin.port), Ollama)
            backend.seen, backend.location, backend.status = [], None, 200
            backend.rows = tags(pin)
            servers[pin] = stack.enter_context(running(backend))
        origin = origin_proxy.OriginServer(
            ("127.0.0.1", 0), origin_proxy.OriginHandler, backend_port=catalog.LOCAL.port,
            jwks_bytes=jwks, jwks_sha256=jwks_digest, ollama_catalog=profile,
        )
        stack.enter_context(running(origin))
        port = origin.server_address[1]
        body = json.dumps({"model": name, "messages": []}).encode()
        path = "/v1/chat/completions"
        call = lambda method, route, **kwargs: _ask(http.client.HTTPConnection, port, method, route, **kwargs)
        assert call("POST", path, body=body)[0] == 403
        assert all(not server.seen for server in servers.values())
        assert call("GET", "/api/tags")[0] == 404
        status, raw = call("GET", "/v1/models")
        assert status == 200 and {m["id"]: m["digest"] for m in json.loads(raw)["data"]} == pins()
        credentials = sign_binding(
            {"Payment-Context": token, "Content-Type": "application/json"}, path=path, body=body
        )
        assert call("POST", path, body=body, headers=credentials)[0] == 200
        assert call("POST", path, body=body, headers=credentials)[0] == 403
        for pin, backend in servers.items():
            pushed = [r["body"] for r in backend.seen if r["method"] == "POST"]
            assert pushed == ([body] if pin == catalog.PLACEMENT[name] else [])
        servers[catalog.CLOUD].rows = []
        assert call("GET", "/v1/models")[0] == 503
        assert call("GET", "/health")[0] == 503
