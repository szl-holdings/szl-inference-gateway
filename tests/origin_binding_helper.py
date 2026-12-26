"""Test-only signer mirroring the szl-inference-guard origin binding."""

from __future__ import annotations

import hashlib
import hmac
import time

SECRET_TEXT = "origin-gate-test-secret-0123456789abcdef"
SECRET = SECRET_TEXT.encode("utf-8")


def sign_binding(
    headers: dict,
    *,
    path: str,
    body: bytes,
    token: str | None = None,
    method: str = "POST",
    timestamp: int | None = None,
    secret: bytes = SECRET,
    claimed: str | None = None,
) -> dict:
    if token is None:
        token = next(v for k, v in headers.items() if k.lower() == "payment-context")
    ts = str(int(time.time()) if timestamp is None else timestamp)
    digest = hashlib.sha256(body).hexdigest() if claimed is None else claimed
    message = "\n".join((
        "szl-origin-gate-v1",
        method,
        path,
        digest,
        ts,
        hashlib.sha256(token.encode("utf-8")).hexdigest(),
    )).encode("ascii")
    out = dict(headers)
    out.update({
        "X-SZL-Origin-Gate": "v1",
        "X-SZL-Origin-Body-Sha256": digest,
        "X-SZL-Origin-Timestamp": ts,
        "X-SZL-Origin-Signature": hmac.new(secret, message, hashlib.sha256).hexdigest(),
    })
    return out
