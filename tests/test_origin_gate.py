"""Focused origin-gate tests using disposable in-memory Ed25519 keys."""

from __future__ import annotations

import base64
import hashlib
import json

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from origin_binding_helper import SECRET, sign_binding
from szl_inference_gateway.origin_gate import ReplayCache, authorize_payment_context

NOW = 1_800_000_000
RESOURCE = "https://inference.a-11-oy.com/v1/chat/completions"
PATH = "/v1/chat/completions"
BODY = b'{"model":"x"}'


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _evidence() -> tuple[str, bytes, str]:
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    jwks = json.dumps(
        {
            "keys": [
                {
                    "kty": "OKP",
                    "crv": "Ed25519",
                    "use": "sig",
                    "alg": "EdDSA",
                    "kid": "test-key-1",
                    "x": _b64(public),
                }
            ]
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    claims = {
        "iat": NOW - 10,
        "nbf": NOW - 10,
        "exp": NOW + 100,
        "aud": RESOURCE,
        "scheme": "exact",
        "amount": "20000",
    }
    token = jwt.encode(
        claims,
        private,
        algorithm="EdDSA",
        headers={"kid": "test-key-1"},
    )
    return token, jwks, hashlib.sha256(jwks).hexdigest()


def test_valid_context_is_authorized_once() -> None:
    token, jwks, pin = _evidence()
    cache = ReplayCache()
    body = b'{"model":"x"}'
    headers = sign_binding({"payment-context": token}, path=PATH, body=BODY, timestamp=NOW)
    first = authorize_payment_context(
        headers,
        method="POST",
        path=PATH,
        now_unix=NOW,
        jwks_bytes=jwks,
        expected_jwks_sha256=pin,
        replay_cache=cache,
        body=BODY,
        origin_gate_secret=SECRET,
    )
    second = authorize_payment_context(
        headers,
        method="POST",
        path=PATH,
        now_unix=NOW,
        jwks_bytes=jwks,
        expected_jwks_sha256=pin,
        replay_cache=cache,
        body=BODY,
        origin_gate_secret=SECRET,
    )
    assert first["state"] == "PAYMENT_CONTEXT_AUTHORIZED"
    assert first["inference_forward_authorized"] is True
    assert second["reason"] == "PAYMENT_CONTEXT_REPLAY"
    assert second["inference_forward_authorized"] is False


def test_missing_context_and_unapproved_route_are_held() -> None:
    _, jwks, pin = _evidence()
    cache = ReplayCache()
    missing = authorize_payment_context(
        {},
        method="POST",
        path=PATH,
        now_unix=NOW,
        jwks_bytes=jwks,
        expected_jwks_sha256=pin,
        replay_cache=cache,
        body=BODY,
        origin_gate_secret=SECRET,
    )
    wrong_route = authorize_payment_context(
        {"PAYMENT-CONTEXT": "not-used"},
        method="POST",
        path=PATH + "?alternate=1",
        now_unix=NOW,
        jwks_bytes=jwks,
        expected_jwks_sha256=pin,
        replay_cache=cache,
        body=BODY,
        origin_gate_secret=SECRET,
    )
    assert missing["reason"] == "PAYMENT_CONTEXT_MISSING_OR_INVALID"
    assert wrong_route["reason"] == "COMPUTE_ROUTE_NOT_APPROVED"
    assert missing["inference_forward_authorized"] is False
    assert wrong_route["inference_forward_authorized"] is False


def test_pin_mismatch_is_held() -> None:
    token, jwks, _ = _evidence()
    result = authorize_payment_context(
        {"Payment-Context": token},
        method="POST",
        path=PATH,
        now_unix=NOW,
        jwks_bytes=jwks,
        expected_jwks_sha256="0" * 64,
        replay_cache=ReplayCache(),
    )
    assert result["reason"] == "JWKS_PIN_MISMATCH"
    assert result["inference_forward_authorized"] is False


def test_durable_gate_denies_replay_and_unavailable_storage(tmp_path, monkeypatch):
    import os
    import pytest
    from szl_inference_gateway.replay_store import SQLiteReplayCache, initialize

    if not hasattr(os, "getuid"):
        pytest.skip("POSIX file permissions")
    tmp_path.chmod(0o700)
    path = tmp_path / "payments.sqlite"
    initialize(path)
    token, jwks, pin = _evidence()

    def authorize(store, header):
        return authorize_payment_context(
            sign_binding({"payment-context": header}, path=PATH, body=BODY, timestamp=NOW),
            method="POST", path=PATH, body=BODY, origin_gate_secret=SECRET,
            now_unix=NOW, jwks_bytes=jwks, expected_jwks_sha256=pin,
            replay_cache=store,
        )

    monkeypatch.setattr(SQLiteReplayCache, "_wall_seconds", staticmethod(lambda: NOW + 101))
    late = SQLiteReplayCache(str(path))
    assert authorize(late, token)["reason"] == "TIME_CLAIM_INVALID"
    monkeypatch.setattr(SQLiteReplayCache, "_wall_seconds", staticmethod(lambda: NOW + 61))
    assert authorize(late, token)["reason"] == "ORIGIN_GATE_TIMESTAMP_INVALID"
    monkeypatch.setattr(SQLiteReplayCache, "_wall_seconds", staticmethod(lambda: NOW + 1))
    first = SQLiteReplayCache(str(path))
    assert not authorize(first, "invalid")["inference_forward_authorized"]
    assert authorize(first, token)["inference_forward_authorized"]
    second = SQLiteReplayCache(str(path))
    assert authorize(second, token)["reason"] == "PAYMENT_CONTEXT_REPLAY"
    path.rename(tmp_path / "offline")
    denied = authorize(second, token)
    assert denied["state"] == "HOLD"
    assert not denied["inference_forward_authorized"]
    assert denied["reason"] == "PAYMENT_CONTEXT_DENIED"
