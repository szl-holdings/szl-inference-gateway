"""Tier-pinned pricing contract tests (the PRICING_TIERS.md advisory follow-up).

Two layers, both offline:
1. TierTableValidationTests — stdlib-only table validation (runs anywhere).
2. TierGateIntegrationTests — the origin gate admitting exact tier-pinned
   amounts with disposable in-memory Ed25519 evidence. Requires PyJWT +
   cryptography (the project test extra); skips honestly when absent in a
   local seat and executes in CI where the extra is installed.

No network, no owner keys, no deployment or revenue claims: a tier admission
here proves the source contract's admission semantics only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import unittest

from origin_binding_helper import SECRET, sign_binding
from szl_inference_gateway import pricing_tiers as pt
from szl_inference_gateway.pricing_tiers import TierTableInvalid

CHAT = "https://inference.a-11-oy.com/v1/chat/completions"
COMPLETIONS = "https://inference.a-11-oy.com/v1/completions"
CHAT_PATH = "/v1/chat/completions"
NOW = 1_800_000_000
BODY = b'{"model":"x"}'

try:
    import jwt
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    _CRYPTO_AVAILABLE = True
except Exception:  # pragma: no cover - honest local skip; CI installs the extra
    _CRYPTO_AVAILABLE = False


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


class TierTableValidationTests(unittest.TestCase):
    def test_happy_path_freezes_exact_amount_pins(self):
        table = pt.build_tier_table(
            {CHAT: ("20000", "1000000"), COMPLETIONS: ("1000000",)}
        )
        self.assertEqual(table[CHAT], frozenset({"20000", "1000000"}))
        self.assertEqual(table[COMPLETIONS], frozenset({"1000000"}))
        self.assertIsInstance(table[CHAT], frozenset)

    def test_advisory_span_bounds_are_the_declared_constants(self):
        self.assertEqual(pt.ADVISORY_MIN_ATOMIC, "1000000")
        self.assertEqual(pt.ADVISORY_MAX_ATOMIC, "10000000")
        self.assertEqual(pt.ECONOMY_AMOUNT_ATOMIC, "20000")
        table = pt.build_tier_table({CHAT: ("1000000", "10000000")})
        self.assertEqual(table[CHAT], frozenset({"1000000", "10000000"}))

    def test_non_mapping_rejected(self):
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table(["not-a-mapping"])
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table(None)

    def test_unknown_resource_rejected(self):
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table({"https://evil.invalid/v1/chat": ("20000",)})
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table({None: ("20000",)})

    def test_string_amount_container_rejected(self):
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table({CHAT: "20000"})

    def test_bad_amounts_rejected(self):
        bad = [
            0,
            -1,
            "0",
            "-1",
            "abc",
            "",
            "020000",
            "10000001",
            20000,
            None,
            "1e6",
            " 1000000",
            "١٠٠٠",
            3.5,
            ("20000",),
        ]
        for amount in bad:
            with self.subTest(amount=repr(amount)):
                with self.assertRaises(TierTableInvalid):
                    pt.build_tier_table({CHAT: (amount,)})

    def test_empty_amount_set_and_empty_table_rejected(self):
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table({CHAT: ()})
        with self.assertRaises(TierTableInvalid):
            pt.build_tier_table({})

    def test_amounts_for_returns_pins_or_none(self):
        table = pt.build_tier_table({CHAT: ("20000",)})
        self.assertEqual(pt.amounts_for(table, CHAT), frozenset({"20000"}))
        self.assertIsNone(pt.amounts_for(table, COMPLETIONS))
        self.assertIsNone(pt.amounts_for(["garbage"], CHAT))
        self.assertIsNone(pt.amounts_for(table, None))

    def test_tier_summary_is_counts_only(self):
        table = pt.build_tier_table({CHAT: ("20000", "1000000")})
        summary = pt.tier_summary(table)
        self.assertEqual(summary["schema"], pt.SCHEMA)
        self.assertEqual(summary["state"], "VALID")
        self.assertEqual(summary["routes"], 1)
        self.assertEqual(summary["amount_pins"], 2)
        self.assertEqual(pt.tier_summary(["garbage"])["state"], "INVALID")


class TierGateBranchTests(unittest.TestCase):
    """Stdlib-only wiring checks: the gate passes the right allowlist per
    branch and holds unpinned routes before any JWT verification runs."""

    def _authorize(self, tier_table):
        from unittest.mock import patch

        from szl_inference_gateway import origin_gate as og

        captured = {}

        def fake_check(token, jwks, pin, *, method, resource, now_unix, amount_allowlist=None):
            captured["amount_allowlist"] = amount_allowlist
            captured["resource"] = resource

        with patch.object(og, "_check_context", side_effect=fake_check):
            return og.authorize_payment_context(
                sign_binding({"PAYMENT-CONTEXT": "t" * 40}, path=CHAT_PATH, body=BODY, timestamp=NOW),
                method="POST",
                path=CHAT_PATH,
                now_unix=NOW,
                jwks_bytes=b"jwks",
                expected_jwks_sha256="0" * 64,
                replay_cache=og.ReplayCache(),
                tier_table=tier_table,
                body=BODY,
                origin_gate_secret=SECRET,
            ), captured

    def test_pinned_route_passes_the_frozen_allowlist(self):
        table = pt.build_tier_table({CHAT: ("20000", "1000000")})
        result, captured = self._authorize(table)
        self.assertEqual(result["state"], "PAYMENT_CONTEXT_AUTHORIZED")
        self.assertEqual(captured["amount_allowlist"], frozenset({"20000", "1000000"}))
        self.assertEqual(captured["resource"], CHAT)

    def test_route_absent_from_the_table_holds_before_jwt_work(self):
        table = pt.build_tier_table({COMPLETIONS: ("1000000",)})
        result, captured = self._authorize(table)
        self.assertEqual(result["state"], "HOLD")
        self.assertEqual(result["reason"], "COMPUTE_ROUTE_NOT_APPROVED")
        self.assertIsNone(captured.get("amount_allowlist"))

    def test_legacy_mode_passes_none_allowlist(self):
        result, captured = self._authorize(None)
        self.assertEqual(result["state"], "PAYMENT_CONTEXT_AUTHORIZED")
        self.assertIsNone(captured["amount_allowlist"])

    def test_malformed_tables_deny_never_permit(self):
        for bad in (["garbage"], {CHAT: "20000"}, {CHAT: ()}, {CHAT: {"20000"}}, "table"):
            with self.subTest(table=repr(bad)):
                result, _ = self._authorize(bad)
                self.assertEqual(result["state"], "HOLD")
                self.assertFalse(result["inference_forward_authorized"])


@unittest.skipUnless(
    _CRYPTO_AVAILABLE,
    "PyJWT/cryptography absent in this seat; the CI test extra installs them",
)
class TierGateIntegrationTests(unittest.TestCase):
    def _evidence(self, amount: str = "20000"):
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
            "aud": CHAT,
            "scheme": "exact",
            "amount": amount,
        }
        token = jwt.encode(
            claims, private, algorithm="EdDSA", headers={"kid": "test-key-1"}
        )
        return token, jwks, hashlib.sha256(jwks).hexdigest()

    def _authorize(self, token, jwks, pin, *, tier_table=None, replay_cache=None):
        from szl_inference_gateway.origin_gate import (
            ReplayCache,
            authorize_payment_context,
        )

        return authorize_payment_context(
            sign_binding({"PAYMENT-CONTEXT": token}, path=CHAT_PATH, body=BODY, timestamp=NOW),
            method="POST",
            path=CHAT_PATH,
            now_unix=NOW,
            jwks_bytes=jwks,
            expected_jwks_sha256=pin,
            replay_cache=replay_cache or ReplayCache(),
            tier_table=tier_table,
            body=BODY,
            origin_gate_secret=SECRET,
        )

    def test_tier_table_admits_economy_and_advisory_exact_pins(self):
        from szl_inference_gateway.origin_gate import ReplayCache

        table = pt.build_tier_table({CHAT: ("20000", "1000000")})
        for amount in ("20000", "1000000"):
            with self.subTest(amount=amount):
                token, jwks, pin = self._evidence(amount)
                result = self._authorize(
                    token, jwks, pin, tier_table=table, replay_cache=ReplayCache()
                )
                self.assertEqual(result["state"], "PAYMENT_CONTEXT_AUTHORIZED")
                self.assertTrue(result["inference_forward_authorized"])

    def test_tier_admission_still_consumes_the_token_once(self):
        from szl_inference_gateway.origin_gate import ReplayCache

        table = pt.build_tier_table({CHAT: ("1000000",)})
        token, jwks, pin = self._evidence("1000000")
        cache = ReplayCache()
        first = self._authorize(token, jwks, pin, tier_table=table, replay_cache=cache)
        second = self._authorize(token, jwks, pin, tier_table=table, replay_cache=cache)
        self.assertEqual(first["state"], "PAYMENT_CONTEXT_AUTHORIZED")
        self.assertEqual(second["reason"], "PAYMENT_CONTEXT_REPLAY")
        self.assertFalse(second["inference_forward_authorized"])

    def test_amount_outside_the_pinned_set_is_held(self):
        table = pt.build_tier_table({CHAT: ("20000", "1000000")})
        token, jwks, pin = self._evidence("2500000")  # $2.50 not pinned
        result = self._authorize(token, jwks, pin, tier_table=table)
        self.assertEqual(result["state"], "HOLD")
        self.assertEqual(result["reason"], "PAYMENT_AMOUNT_INVALID")
        self.assertFalse(result["inference_forward_authorized"])

    def test_route_without_pinned_amounts_is_route_held(self):
        # The table pins only /v1/completions; the chat route is not admitted.
        table = pt.build_tier_table({COMPLETIONS: ("1000000",)})
        token, jwks, pin = self._evidence("1000000")
        result = self._authorize(token, jwks, pin, tier_table=table)
        self.assertEqual(result["state"], "HOLD")
        self.assertEqual(result["reason"], "COMPUTE_ROUTE_NOT_APPROVED")

    def test_malformed_tier_table_denies_never_permits(self):
        token, jwks, pin = self._evidence("20000")
        for bad_table in (["garbage"], {"garbage": True}, {CHAT: "20000"}, {CHAT: ()}):
            with self.subTest(table=repr(bad_table)):
                result = self._authorize(token, jwks, pin, tier_table=bad_table)
                self.assertEqual(result["state"], "HOLD")
                self.assertFalse(result["inference_forward_authorized"])

    def test_legacy_default_pin_unchanged_without_a_tier_table(self):
        # No tier_table: the exact economy pin is the only admitted amount.
        advisory, jwks, pin = self._evidence("1000000")
        result = self._authorize(advisory, jwks, pin)
        self.assertEqual(result["state"], "HOLD")
        self.assertEqual(result["reason"], "PAYMENT_AMOUNT_INVALID")
        economy, jwks2, pin2 = self._evidence("20000")
        admitted = self._authorize(economy, jwks2, pin2)
        self.assertEqual(admitted["state"], "PAYMENT_CONTEXT_AUTHORIZED")


if __name__ == "__main__":
    unittest.main()
