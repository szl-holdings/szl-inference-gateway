"""Provide the disposable origin-gate HMAC secret to proxy tests."""

import os

os.environ.setdefault("ORIGIN_GATE_HMAC_SECRET", "origin-gate-test-secret-0123456789abcdef")
