"""Validate launch-time Ollama profile selection without opening a listener."""

import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from test_catalog_deadline_profile import catalog, origin_proxy, pins


class OriginEnvironmentTests(unittest.TestCase):
    def start(self, *, env_profile=None, pin_profile=None, args=()):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_file = root / "jwks.json"
            key_file.write_bytes(b"{}")
            env = {
                "ORIGIN_BACKEND_PORT": str(catalog.LOCAL.port),
                "PAYMENT_CONTEXT_JWKS_FILE": str(key_file),
                "PAYMENT_CONTEXT_JWKS_SHA256": "0" * 64,
            }
            if env_profile is not None:
                env["ORIGIN_OLLAMA_PROFILE"] = env_profile
            if pin_profile is not None:
                pin_file = root / "pins.json"
                pin_file.write_text(json.dumps(pins(pin_profile)), encoding="utf-8")
                env["ORIGIN_OLLAMA_CATALOG_FILE"] = str(pin_file)
            with (
                patch.dict(os.environ, env, clear=True),
                patch.object(sys, "argv", ["origin_proxy.py", *args]),
                patch.object(origin_proxy, "OriginServer") as server,
                redirect_stdout(StringIO()),
            ):
                try:
                    origin_proxy.main()
                except SystemExit:
                    server.assert_not_called()
                    raise
                server.return_value.serve_forever.assert_called_once_with()
                return server.call_args.kwargs["ollama_catalog"]

    def test_env_profiles_and_legacy_default(self):
        self.assertIsNone(self.start())
        self.assertEqual(self.start(pin_profile=catalog.MIXED).profile, catalog.MIXED)
        for profile in catalog.PROFILES:
            with self.subTest(profile=profile):
                selected = self.start(env_profile=profile, pin_profile=profile)
                self.assertEqual(selected.profile, profile)
                self.assertEqual(selected.pins, pins(profile))

    def test_invalid_or_empty_env_never_selects_mixed(self):
        for invalid in ("", "unknown", "mixed ", "BLACKWELL-LOCAL-ONLY"):
            with (
                self.subTest(profile=invalid),
                self.assertRaisesRegex(SystemExit, "^OLLAMA_CATALOG_PROFILE_INVALID$"),
            ):
                self.start(env_profile=invalid, pin_profile=catalog.MIXED)

    def test_env_profile_without_pins_never_starts(self):
        for profile in catalog.PROFILES:
            with (
                self.subTest(profile=profile),
                self.assertRaisesRegex(SystemExit, "^OLLAMA_CATALOG_PROFILE_REQUIRES_PINS$"),
            ):
                self.start(env_profile=profile)

    def test_env_profile_requires_exact_pin_set(self):
        for profile, wrong_set in (
            (None, catalog.BLACKWELL_LOCAL_ONLY),
            (catalog.MIXED, catalog.BLACKWELL_LOCAL_ONLY),
            (catalog.BLACKWELL_LOCAL_ONLY, catalog.MIXED),
        ):
            with (
                self.subTest(profile=profile),
                self.assertRaisesRegex(SystemExit, "^OLLAMA_CATALOG_PINS_INVALID$"),
            ):
                self.start(env_profile=profile, pin_profile=wrong_set)

    def test_explicit_cli_profile_takes_precedence_over_environment(self):
        selected = self.start(
            env_profile=catalog.MIXED,
            pin_profile=catalog.BLACKWELL_LOCAL_ONLY,
            args=("--ollama-profile", catalog.BLACKWELL_LOCAL_ONLY),
        )
        self.assertEqual(selected.profile, catalog.BLACKWELL_LOCAL_ONLY)
        self.assertEqual(selected.pins, pins(catalog.BLACKWELL_LOCAL_ONLY))
