"""Negative and positive tests for the guard-signed body_sha256 origin binding."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import socket
import sys
import threading
from pathlib import Path

import pytest

from origin_binding_helper import SECRET, sign_binding
from test_origin_gate import BODY, NOW, PATH, _evidence
from szl_inference_gateway.origin_gate import (
    EMPTY_BODY_SHA256,
    ReplayCache,
    authorize_payment_context,
    load_origin_gate_secret,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "recipe") not in sys.path:
    sys.path.insert(0, str(ROOT / "recipe"))


class DupHeaders(dict):
    """Mapping exposing duplicate header lines like http.client.HTTPMessage."""

    def __init__(self, base: dict, duplicates: dict[str, list[str]]):
        super().__init__(base)
        self._duplicates = {k.lower(): v for k, v in duplicates.items()}

    def get_all(self, name, failobj=None):
        if name.lower() in self._duplicates:
            return list(self._duplicates[name.lower()])
        for key, value in self.items():
            if key.lower() == name.lower():
                return [value]
        return failobj


def _call(headers, *, body=BODY, secret=SECRET, cache=None, path=PATH, method="POST", now=NOW):
    return authorize_payment_context(
        headers,
        method=method,
        path=path,
        now_unix=now,
        jwks_bytes=_call.jwks,
        expected_jwks_sha256=_call.pin,
        replay_cache=cache or ReplayCache(),
        body=body,
        origin_gate_secret=secret,
    )


@pytest.fixture()
def signed():
    token, jwks, pin = _evidence()
    _call.jwks, _call.pin = jwks, pin
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW)
    return token, headers


def _held(result, reason):
    assert result["state"] == "HOLD"
    assert result["reason"] == reason
    assert result["inference_forward_authorized"] is False
    assert result["production_authorized"] is False


def test_empty_body_constant_matches_spec():
    assert EMPTY_BODY_SHA256 == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def test_matching_body_is_authorized(signed):
    _, headers = signed
    result = _call(headers)
    assert result["state"] == "PAYMENT_CONTEXT_AUTHORIZED"
    assert result["reason"] == "SIGNED_CONTEXT_BODY_BINDING_AND_REPLAY_CHECKS_PASSED"


def test_signed_empty_body_is_authorized(signed):
    token, _ = signed
    headers = sign_binding({"payment-context": token}, path=PATH, body=b"", timestamp=NOW)
    assert headers["X-SZL-Origin-Body-Sha256"] == EMPTY_BODY_SHA256
    assert _call(headers, body=b"")["state"] == "PAYMENT_CONTEXT_AUTHORIZED"


def test_altered_body_is_mismatch(signed):
    _, headers = signed
    _held(_call(headers, body=BODY + b" "), "ORIGIN_BODY_SHA256_MISMATCH")


def test_empty_body_presented_against_nonempty_binding(signed):
    _, headers = signed
    _held(_call(headers, body=b""), "ORIGIN_BODY_SHA256_MISMATCH")


def test_missing_binding_is_held(signed):
    token, _ = signed
    _held(_call({"payment-context": token}), "ORIGIN_BODY_SHA256_MISSING")


def test_partial_binding_is_held(signed):
    _, headers = signed
    for drop in ("X-SZL-Origin-Gate", "X-SZL-Origin-Body-Sha256", "X-SZL-Origin-Timestamp", "X-SZL-Origin-Signature"):
        partial = {k: v for k, v in headers.items() if k != drop}
        _held(_call(partial), "ORIGIN_BODY_SHA256_MISSING")


@pytest.mark.parametrize("bad", ["", "zz", "abc", "e3b0c442", "g" * 64, "0" * 63, "0" * 65, "sha256:" + "0" * 64, " " + "0" * 64])
def test_malformed_body_hash_is_held(signed, bad):
    token, _ = signed
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW, claimed=bad)
    _held(_call(headers), "ORIGIN_BODY_SHA256_MALFORMED")


def test_uppercase_hex_is_held(signed):
    token, _ = signed
    upper = hashlib.sha256(BODY).hexdigest().upper()
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW, claimed=upper)
    _held(_call(headers), "ORIGIN_BODY_SHA256_MALFORMED")


def test_unsigned_client_supplied_hash_is_held(signed):
    token, _ = signed
    headers = {
        "payment-context": token,
        "X-SZL-Origin-Body-Sha256": hashlib.sha256(BODY).hexdigest(),
    }
    _held(_call(headers), "ORIGIN_BODY_SHA256_MISSING")


def test_client_hash_with_forged_signature_is_held(signed):
    token, _ = signed
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW)
    headers["X-SZL-Origin-Signature"] = "0" * 64
    _held(_call(headers), "ORIGIN_GATE_SIGNATURE_INVALID")


def test_tampered_signature_is_held(signed):
    _, headers = signed
    sig = headers["X-SZL-Origin-Signature"]
    headers["X-SZL-Origin-Signature"] = ("1" if sig[0] != "1" else "2") + sig[1:]
    _held(_call(headers), "ORIGIN_GATE_SIGNATURE_INVALID")


def test_wrong_secret_is_held(signed):
    token, _ = signed
    headers = sign_binding(
        {"payment-context": token}, path=PATH, body=BODY, timestamp=NOW,
        secret=b"attacker-controlled-secret-0123456789",
    )
    _held(_call(headers), "ORIGIN_GATE_SIGNATURE_INVALID")


@pytest.mark.parametrize("secret", [None, b"", b"short", "origin-gate-test-secret-0123456789abcdef"])
def test_missing_or_weak_origin_secret_fails_closed(signed, secret):
    _, headers = signed
    _held(_call(headers, secret=secret), "ORIGIN_GATE_KEY_UNAVAILABLE")


def test_body_not_supplied_fails_closed(signed):
    _, headers = signed
    _held(_call(headers, body=None), "ORIGIN_BODY_UNAVAILABLE")


@pytest.mark.parametrize("delta", [-61, 61, -3600, 3600])
def test_stale_or_future_timestamp_is_held(signed, delta):
    token, _ = signed
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW + delta)
    _held(_call(headers), "ORIGIN_GATE_TIMESTAMP_INVALID")


@pytest.mark.parametrize("stamp", ["", "-1", "1.5", "12a", " 1800000000"])
def test_malformed_timestamp_is_held(signed, stamp):
    token, headers = signed
    headers = dict(headers)
    headers["X-SZL-Origin-Timestamp"] = stamp
    _held(_call(headers), "ORIGIN_GATE_TIMESTAMP_INVALID")


def test_unsupported_version_is_held(signed):
    _, headers = signed
    headers = dict(headers, **{"X-SZL-Origin-Gate": "v2"})
    _held(_call(headers), "ORIGIN_GATE_VERSION_UNSUPPORTED")


def test_binding_replayed_onto_different_body_is_held(signed):
    token, headers = signed
    other = b'{"model":"y"}'
    # Claim the other body's digest but keep the signature over the original digest.
    forged = dict(headers, **{"X-SZL-Origin-Body-Sha256": hashlib.sha256(other).hexdigest()})
    _held(_call(forged, body=other), "ORIGIN_GATE_SIGNATURE_INVALID")
    _held(_call(headers, body=other), "ORIGIN_BODY_SHA256_MISMATCH")


def test_binding_replayed_onto_different_path_is_held(signed):
    token, _ = signed
    cosmos = "/v1/cosmos/generate"
    # Token audience is the chat resource, so re-sign a chat token for cosmos path:
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW)
    # The chat token's audience does not cover the cosmos resource: denied.
    _held(_call(headers, path=cosmos), "SIGNATURE_OR_AUDIENCE_INVALID")


def test_signature_over_other_path_is_held(signed):
    token, jwks, pin = _evidence()
    _call.jwks, _call.pin = jwks, pin
    headers = sign_binding({"payment-context": token}, path="/v1/cosmos/generate", body=BODY, timestamp=NOW)
    _held(_call(headers, path=PATH), "ORIGIN_GATE_SIGNATURE_INVALID")


def test_signature_over_other_method_is_held(signed):
    token, _ = signed
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW, method="GET")
    _held(_call(headers), "ORIGIN_GATE_SIGNATURE_INVALID")


def test_get_method_is_held_even_with_valid_binding(signed):
    _, headers = signed
    _held(_call(headers, method="GET"), "COMPUTE_ROUTE_NOT_APPROVED")


def test_binding_replayed_with_different_token_is_held(signed):
    token, headers = signed
    other_token, jwks, pin = _evidence()
    _call.jwks, _call.pin = jwks, pin
    swapped = dict(headers, **{"payment-context": other_token})
    _held(_call(swapped), "ORIGIN_GATE_SIGNATURE_INVALID")


def test_duplicate_binding_header_is_held(signed):
    _, headers = signed
    dup = DupHeaders(headers, {"x-szl-origin-body-sha256": [headers["X-SZL-Origin-Body-Sha256"]] * 2})
    _held(_call(dup), "ORIGIN_GATE_HEADER_DUPLICATE")


def test_expired_context_is_held_regardless_of_binding():
    token, jwks, pin = _evidence()
    _call.jwks, _call.pin = jwks, pin
    later = NOW + 1000
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=later)
    _held(_call(headers, now=later), "TIME_CLAIM_INVALID")


def test_token_replay_is_held_even_when_binding_matches(signed):
    _, headers = signed
    cache = ReplayCache()
    assert _call(headers, cache=cache)["state"] == "PAYMENT_CONTEXT_AUTHORIZED"
    _held(_call(headers, cache=cache), "PAYMENT_CONTEXT_REPLAY")


def test_failed_binding_does_not_consume_replay_token(signed):
    _, headers = signed
    cache = ReplayCache()
    _held(_call(headers, body=b"tampered", cache=cache), "ORIGIN_BODY_SHA256_MISMATCH")
    assert _call(headers, cache=cache)["state"] == "PAYMENT_CONTEXT_AUTHORIZED"


def test_secret_loader():
    assert load_origin_gate_secret({}) is None
    assert load_origin_gate_secret({"ORIGIN_GATE_HMAC_SECRET": "short"}) is None
    assert load_origin_gate_secret({"ORIGIN_GATE_HMAC_SECRET": SECRET.decode()}) == SECRET


def test_gate_source_has_no_assert_guards():
    source = (ROOT / "src" / "szl_inference_gateway" / "origin_gate.py").read_text()
    assert "\nassert " not in source and not source.startswith("assert ")
    assert "hmac.compare_digest" in source


# ---- proxy-level checks: denial happens before the backend is dialed ----

import origin_proxy  # noqa: E402
from test_origin_proxy_ssrf import _Backend, _ReuseServer, _payment  # noqa: E402


@pytest.fixture()
def proxy():
    backend = _ReuseServer(("127.0.0.1", 11435), _Backend)
    backend.seen, backend.location, backend.status, backend.body = [], None, 200, b'{"status":"ok"}'
    token, jwks, digest = _payment()
    server = origin_proxy.OriginServer(
        ("127.0.0.1", 0), origin_proxy.OriginHandler,
        backend_port=11435, jwks_bytes=jwks, jwks_sha256=digest,
    )
    threads = [threading.Thread(target=s.serve_forever, daemon=True) for s in (backend, server)]
    for thread in threads:
        thread.start()
    try:
        yield server, backend, token
    finally:
        for s in (server, backend):
            s.shutdown()
            s.server_close()


def _raw(port, method, path, body, header_lines):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.putrequest(method, path, skip_host=False, skip_accept_encoding=True)
        for name, value in header_lines:
            conn.putheader(name, value)
        if body is not None:
            conn.putheader("Content-Length", str(len(body)))
        conn.endheaders()
        if body:
            conn.send(body)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def _lines(headers):
    return list(headers.items()) + [("Connection", "close"), ("Content-Type", "application/json")]


def test_proxy_matching_binding_reaches_backend(proxy):
    server, backend, token = proxy
    headers = sign_binding({"Payment-Context": token}, path=PATH, body=BODY)
    status, _ = _raw(server.server_port, "POST", PATH, BODY, _lines(headers))
    assert status == 200
    assert [item["body"] for item in backend.seen] == [BODY]


def test_proxy_altered_body_denied_before_backend(proxy):
    server, backend, token = proxy
    headers = sign_binding({"Payment-Context": token}, path=PATH, body=BODY)
    status, payload = _raw(server.server_port, "POST", PATH, b'{"model":"evil"}', _lines(headers))
    assert status == 403
    assert json.loads(payload)["admission"]["reason"] == "ORIGIN_BODY_SHA256_MISMATCH"
    assert backend.seen == []


def test_proxy_legacy_payment_only_request_denied_before_backend(proxy):
    server, backend, token = proxy
    status, payload = _raw(server.server_port, "POST", PATH, BODY, _lines({"Payment-Context": token}))
    assert status == 403
    assert json.loads(payload)["admission"]["reason"] == "ORIGIN_BODY_SHA256_MISSING"
    assert backend.seen == []


def test_proxy_duplicate_binding_header_denied(proxy):
    server, backend, token = proxy
    headers = sign_binding({"Payment-Context": token}, path=PATH, body=BODY)
    lines = _lines(headers) + [("X-SZL-Origin-Body-Sha256", headers["X-SZL-Origin-Body-Sha256"])]
    status, payload = _raw(server.server_port, "POST", PATH, BODY, lines)
    assert status == 403
    assert json.loads(payload)["admission"]["reason"] == "ORIGIN_GATE_HEADER_DUPLICATE"
    assert backend.seen == []


def test_proxy_chunked_transfer_encoding_denied(proxy):
    server, backend, token = proxy
    headers = sign_binding({"Payment-Context": token}, path=PATH, body=BODY)
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        conn.putrequest("POST", PATH)
        for name, value in _lines(headers):
            conn.putheader(name, value)
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        conn.send(hex(len(BODY))[2:].encode() + b"\r\n" + BODY + b"\r\n0\r\n\r\n")
        response = conn.getresponse()
        status, payload = response.status, response.read()
    finally:
        conn.close()
    assert status == 400
    assert json.loads(payload)["admission"]["reason"] == "REQUEST_BODY_AMBIGUOUS"
    assert backend.seen == []


def test_proxy_missing_secret_fails_closed(proxy, monkeypatch):
    server, backend, token = proxy
    monkeypatch.delenv("ORIGIN_GATE_HMAC_SECRET", raising=False)
    headers = sign_binding({"Payment-Context": token}, path=PATH, body=BODY)
    status, payload = _raw(server.server_port, "POST", PATH, BODY, _lines(headers))
    assert status == 403
    assert json.loads(payload)["admission"]["reason"] == "ORIGIN_GATE_KEY_UNAVAILABLE"
    assert backend.seen == []


def test_proxy_get_on_paid_route_unchanged(proxy):
    server, backend, _token = proxy
    status, payload = _raw(server.server_port, "GET", PATH, None, [("Connection", "close")])
    assert status == 404
    assert json.loads(payload)["admission"]["reason"] == "ROUTE_NOT_EXPOSED"
    assert backend.seen == []
