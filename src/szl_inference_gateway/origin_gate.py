"""Fail-closed per-request PAYMENT-CONTEXT authorization.

This module is the narrow origin admission gate. It verifies the signed
Cloudflare PAYMENT-CONTEXT JWT against an operator-supplied hash-pinned JWKS,
checks the exact paid route, and consumes each token once in a bounded replay
cache. It never fetches keys or forwards requests.

Paid POST admission also requires the guard-signed origin binding: the
Cloudflare Worker szl-inference-guard signs body_sha256 (lowercase hex
SHA-256 of the exact raw request body) together with the method, path,
timestamp and PAYMENT-CONTEXT token digest using HMAC-SHA256 and a shared
secret held only by the guard and the origin. A missing, malformed, unsigned,
stale or mismatched binding denies before the replay token is consumed and
before any handler or backend runs.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import threading
import time
from collections.abc import Mapping
from typing import Any

from .payment_context_shadow import (
    MAX_LIFETIME_SECONDS,
    EvidenceHold,
    _check_context,
)

from .replay_store import SQLiteReplayCache

ORIGIN_GATE_VERSION = "v1"
ORIGIN_GATE_HEADER = "x-szl-origin-gate"
ORIGIN_BODY_SHA256_HEADER = "x-szl-origin-body-sha256"
ORIGIN_TIMESTAMP_HEADER = "x-szl-origin-timestamp"
ORIGIN_SIGNATURE_HEADER = "x-szl-origin-signature"
ORIGIN_GATE_SECRET_ENV = "ORIGIN_GATE_HMAC_SECRET"
ORIGIN_GATE_MAX_SKEW_SECONDS = 60
ORIGIN_GATE_MIN_SECRET_BYTES = 32
EMPTY_BODY_SHA256 = hashlib.sha256(b"").hexdigest()

_LOWER_HEX_64 = re.compile(r"[0-9a-f]{64}")
_UNIX_SECONDS = re.compile(r"[0-9]{1,12}")

_RESOURCE_BY_PATH = {
    "/v1/chat/completions": "https://inference.a-11-oy.com/v1/chat/completions",
    "/v1/cosmos/generate": "https://inference.a-11-oy.com/v1/cosmos/generate",
}


class ReplayCache:
    """Bounded, process-local one-time token cache."""

    def __init__(self, *, max_entries: int = 10_000) -> None:
        if type(max_entries) is not int or not 1 <= max_entries <= 100_000:
            raise ValueError("REPLAY_CACHE_SIZE_INVALID")
        self._max_entries = max_entries
        self._entries: dict[str, int] = {}
        self._lock = threading.Lock()

    def consume(self, token: str, *, now_unix: int) -> None:
        """Reserve a token once until its maximum lifetime ends."""
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        with self._lock:
            expired = [key for key, expires in self._entries.items() if expires <= now_unix]
            for key in expired:
                del self._entries[key]
            if digest in self._entries:
                raise ValueError("PAYMENT_CONTEXT_REPLAY")
            if len(self._entries) >= self._max_entries:
                raise ValueError("PAYMENT_CONTEXT_REPLAY_CACHE_FULL")
            self._entries[digest] = now_unix + MAX_LIFETIME_SECONDS


def _header(headers: Mapping[str, Any], name: str) -> Any:
    wanted = name.lower()
    for key, value in headers.items():
        if isinstance(key, str) and key.lower() == wanted:
            return value
    return None


def load_origin_gate_secret(environ: Mapping[str, str] | None = None) -> bytes | None:
    """Return the shared guard/origin HMAC secret, or None when unusable.

    None makes every paid POST deny (ORIGIN_GATE_KEY_UNAVAILABLE).
    """
    source = os.environ if environ is None else environ
    value = source.get(ORIGIN_GATE_SECRET_ENV)
    if type(value) is not str:
        return None
    if not value.strip():
        return None
    try:
        raw = value.encode("utf-8")
    except UnicodeError:
        return None
    if len(raw) < ORIGIN_GATE_MIN_SECRET_BYTES:
        return None
    return raw


def origin_gate_signing_input(
    *,
    method: str,
    path: str,
    body_sha256: str,
    timestamp: str,
    payment_context_sha256: str,
) -> bytes:
    """Canonical bytes signed by the guard and re-derived by the origin."""
    return chr(10).join(
        (
            "szl-origin-gate-" + ORIGIN_GATE_VERSION,
            method,
            path,
            body_sha256,
            timestamp,
            payment_context_sha256,
        )
    ).encode("ascii")


def _header_values(headers: Mapping[str, Any], name: str) -> list[Any]:
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        found = get_all(name)
        return [] if found is None else list(found)
    wanted = name.lower()
    return [
        value
        for key, value in headers.items()
        if isinstance(key, str) and key.lower() == wanted
    ]


def _single_binding_header(headers: Mapping[str, Any], name: str) -> str | None:
    values = _header_values(headers, name)
    if not values:
        return None
    if len(values) != 1:
        raise ValueError("ORIGIN_GATE_HEADER_DUPLICATE")
    value = values[0]
    if type(value) is not str:
        raise ValueError("ORIGIN_GATE_HEADER_MALFORMED")
    return value


def check_origin_body_binding(
    headers: Mapping[str, Any],
    *,
    method: str,
    path: str,
    body: bytes | None,
    now_unix: int,
    origin_gate_secret: bytes | None,
) -> str:
    """Verify the guard-signed body_sha256 binding; return the bound digest.

    Raises ValueError with a fixed reason on any failure (fail closed).
    """
    if type(origin_gate_secret) is not bytes or len(origin_gate_secret) < ORIGIN_GATE_MIN_SECRET_BYTES:
        raise ValueError("ORIGIN_GATE_KEY_UNAVAILABLE")
    if type(body) is not bytes:
        raise ValueError("ORIGIN_BODY_UNAVAILABLE")
    if type(method) is not str or method != "POST" or type(path) is not str or path not in _RESOURCE_BY_PATH:
        raise ValueError("COMPUTE_ROUTE_NOT_APPROVED")
    version = _single_binding_header(headers, ORIGIN_GATE_HEADER)
    claimed = _single_binding_header(headers, ORIGIN_BODY_SHA256_HEADER)
    timestamp = _single_binding_header(headers, ORIGIN_TIMESTAMP_HEADER)
    signature = _single_binding_header(headers, ORIGIN_SIGNATURE_HEADER)
    if version is None or claimed is None or timestamp is None or signature is None:
        raise ValueError("ORIGIN_BODY_SHA256_MISSING")
    if version != ORIGIN_GATE_VERSION:
        raise ValueError("ORIGIN_GATE_VERSION_UNSUPPORTED")
    if _LOWER_HEX_64.fullmatch(claimed) is None:
        raise ValueError("ORIGIN_BODY_SHA256_MALFORMED")
    if _LOWER_HEX_64.fullmatch(signature) is None:
        raise ValueError("ORIGIN_GATE_SIGNATURE_MALFORMED")
    if _UNIX_SECONDS.fullmatch(timestamp) is None:
        raise ValueError("ORIGIN_GATE_TIMESTAMP_INVALID")
    if type(now_unix) is not int or abs(now_unix - int(timestamp)) > ORIGIN_GATE_MAX_SKEW_SECONDS:
        raise ValueError("ORIGIN_GATE_TIMESTAMP_INVALID")
    token = _header(headers, "PAYMENT-CONTEXT")
    if type(token) is not str:
        raise ValueError("PAYMENT_CONTEXT_MISSING_OR_INVALID")
    expected_signature = hmac.new(
        origin_gate_secret,
        origin_gate_signing_input(
            method=method,
            path=path,
            body_sha256=claimed,
            timestamp=timestamp,
            payment_context_sha256=hashlib.sha256(token.encode("utf-8")).hexdigest(),
        ),
        hashlib.sha256,
    ).hexdigest()
    if not hmac.compare_digest(expected_signature.encode("ascii"), signature.encode("ascii")):
        raise ValueError("ORIGIN_GATE_SIGNATURE_INVALID")
    actual = hashlib.sha256(body).hexdigest()
    if not hmac.compare_digest(actual.encode("ascii"), claimed.encode("ascii")):
        raise ValueError("ORIGIN_BODY_SHA256_MISMATCH")
    return actual


def authorize_payment_context(
    headers: Mapping[str, Any],
    *,
    method: str,
    path: str,
    now_unix: int | None = None,
    jwks_bytes: bytes | None,
    expected_jwks_sha256: str | None,
    replay_cache: ReplayCache | SQLiteReplayCache,
    tier_table: Mapping[str, frozenset[str]] | None = None,
    body: bytes | None = None,
    origin_gate_secret: bytes | None = None,
) -> dict[str, Any]:
    """Return a fixed authorization decision for one origin request.

    body is the exact raw request-body bytes. body or origin_gate_secret
    left as None denies (fail closed).
    """
    now = int(time.time()) if now_unix is None else now_unix
    resource = _RESOURCE_BY_PATH.get(path) if type(path) is str else None
    token = _header(headers, "PAYMENT-CONTEXT")
    try:
        amount_allowlist = None
        if tier_table is not None:
            pinned = tier_table.get(resource) if resource is not None else None
            if not isinstance(pinned, frozenset) or not pinned:
                # The tier table IS the route pin: a route without pinned
                # amounts is not admitted, never permissive (fail-closed).
                raise EvidenceHold("COMPUTE_ROUTE_NOT_APPROVED")
            amount_allowlist = pinned

        def verify_at(at: int) -> None:
            _check_context(
                token,
                jwks_bytes,
                expected_jwks_sha256,
                method=method,
                resource=resource,
                now_unix=at,
                amount_allowlist=amount_allowlist,
            )
            check_origin_body_binding(
                headers,
                method=method,
                path=path,
                body=body,
                now_unix=at,
                origin_gate_secret=origin_gate_secret,
            )

        verify_at(now)
        if isinstance(replay_cache, SQLiteReplayCache):
            # Recheck both time windows if acquiring the lock crossed a second.
            replay_cache.consume(token, now_unix=now, revalidate=verify_at)
        else:
            replay_cache.consume(token, now_unix=now)
    except Exception as exc:  # noqa: BLE001 - all gate failures deny
        reason = str(exc) if str(exc) in {
            "COMPUTE_ROUTE_NOT_APPROVED", "CLOCK_UNAVAILABLE",
            "PAYMENT_CONTEXT_MISSING_OR_INVALID", "INVALID_JWT_ENCODING",
            "UNSUPPORTED_JWT_HEADER", "CLAIMS_INVALID", "JWKS_UNAVAILABLE",
            "JWKS_PIN_INVALID", "JWKS_PIN_MISMATCH", "JWKS_INVALID",
            "SIGNING_KEY_UNKNOWN", "JWT_VERIFIER_UNAVAILABLE",
            "SIGNATURE_OR_AUDIENCE_INVALID", "AUDIENCE_INVALID",
            "PAYMENT_SCHEME_INVALID", "PAYMENT_AMOUNT_INVALID",
            "TIME_CLAIM_INVALID", "PAYMENT_CONTEXT_REPLAY",
            "PAYMENT_CONTEXT_REPLAY_CACHE_FULL",
            "ORIGIN_GATE_KEY_UNAVAILABLE", "ORIGIN_BODY_UNAVAILABLE",
            "ORIGIN_BODY_SHA256_MISSING", "ORIGIN_BODY_SHA256_MALFORMED",
            "ORIGIN_BODY_SHA256_MISMATCH", "ORIGIN_GATE_HEADER_DUPLICATE",
            "ORIGIN_GATE_HEADER_MALFORMED", "ORIGIN_GATE_VERSION_UNSUPPORTED",
            "ORIGIN_GATE_SIGNATURE_MALFORMED", "ORIGIN_GATE_SIGNATURE_INVALID",
            "ORIGIN_GATE_TIMESTAMP_INVALID",
        } else "PAYMENT_CONTEXT_DENIED"
        return {
            "state": "HOLD",
            "reason": reason,
            "inference_forward_authorized": False,
            "production_authorized": False,
            "replay_prevention_verified": False,
        }
    return {
        "state": "PAYMENT_CONTEXT_AUTHORIZED",
        "reason": "SIGNED_CONTEXT_BODY_BINDING_AND_REPLAY_CHECKS_PASSED",
        "inference_forward_authorized": True,
        "production_authorized": True,
        "replay_prevention_verified": True,
    }
