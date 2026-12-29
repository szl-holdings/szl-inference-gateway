"""Check the production boot path without any live credential or backend."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from origin_binding_helper import SECRET
from test_origin_gate import _evidence
from test_catalog_deadline_profile import origin_proxy, pins


ROOT = Path(__file__).resolve().parents[1]
STRICT_OPTIONS = ("--check-paid-config", "--require-paid-config")


@pytest.fixture
def config(tmp_path):
    _, jwks, digest = _evidence()
    path = tmp_path / "keys.json"
    path.write_bytes(jwks)
    return {
        "PAYMENT_CONTEXT_JWKS_FILE": str(path),
        "PAYMENT_CONTEXT_JWKS_SHA256": digest,
        "ORIGIN_GATE_HMAC_SECRET": SECRET.decode(),
        "ORIGIN_BACKEND_PORT": "11435",
    }


def start(config, *args):
    with (
        patch.dict(os.environ, config, clear=True),
        patch.object(sys, "argv", ["origin_proxy.py", *args]),
        patch.object(origin_proxy, "OriginServer") as server,
    ):
        try:
            origin_proxy.main()
        except SystemExit:
            server.assert_not_called()
            raise
        return server


@pytest.mark.parametrize("option", STRICT_OPTIONS)
@pytest.mark.parametrize("secret", [None, "x" * 31, " " * 32, "\udcff" * 32])
def test_unusable_shared_binding_refuses_paid_start(config, option, secret, capsys):
    if secret is None:
        del config["ORIGIN_GATE_HMAC_SECRET"]
    else:
        config["ORIGIN_GATE_HMAC_SECRET"] = secret
    with pytest.raises(SystemExit, match="^ORIGIN_GATE_KEY_UNAVAILABLE$"):
        start(config, option)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("option", STRICT_OPTIONS)
@pytest.mark.parametrize("error", ["JWKS_PIN_INVALID", "JWKS_PIN_MISMATCH", "JWKS_INVALID", "JWKS_UNAVAILABLE"])
def test_unusable_pinned_keyset_refuses_paid_start(config, option, error):
    if error == "JWKS_PIN_INVALID":
        config["PAYMENT_CONTEXT_JWKS_SHA256"] = "invalid"
    elif error == "JWKS_PIN_MISMATCH":
        config["PAYMENT_CONTEXT_JWKS_SHA256"] = "0" * 64
    else:
        data = b"{}" if error == "JWKS_INVALID" else b"x" * (origin_proxy.MAX_JWKS_BYTES + 1)
        Path(config["PAYMENT_CONTEXT_JWKS_FILE"]).write_bytes(data)
        config["PAYMENT_CONTEXT_JWKS_SHA256"] = hashlib.sha256(data).hexdigest()
    with pytest.raises(SystemExit, match=f"^{error}$"):
        start(config, option)


def test_key_conversion_failure_is_redacted(config):
    with (
        patch("jwt.PyJWK.from_dict", side_effect=ValueError("private input")),
        pytest.raises(SystemExit, match="^JWT_VERIFIER_UNAVAILABLE$"),
    ):
        start(config, "--check-paid-config")


def test_preflight_exits_without_listener_and_the_server_rechecks(config, capsys):
    start(config, "--check-paid-config").assert_not_called()
    assert json.loads(capsys.readouterr().out) == {"paid_config": "validated"}
    Path(config["PAYMENT_CONTEXT_JWKS_FILE"]).write_bytes(b"{}")
    with pytest.raises(SystemExit, match="^JWKS_PIN_MISMATCH$"):
        start(config, "--require-paid-config")


def test_paid_launch_and_standalone_metadata_report_distinct_states(config, capsys):
    start(config, "--require-paid-config").return_value.serve_forever.assert_called_once()
    assert json.loads(capsys.readouterr().out)["origin_gate"] == "ready"
    del config["ORIGIN_GATE_HMAC_SECRET"]
    server = start(config)
    server.return_value.serve_forever.assert_called_once()
    assert server.call_args.kwargs["jwks_bytes"] == b""
    assert json.loads(capsys.readouterr().out)["origin_gate"] == "metadata_only"


@pytest.mark.parametrize("port,reason", [
    (None, "ORIGIN_GATE_KEY_UNAVAILABLE"),
    ("11435", "COSMOS_BACKEND_PORT_INVALID"),
])
def test_recipe_checks_before_downloads_and_enforces_each_launch(config, port, reason):
    recipe = (ROOT / "recipe" / "entrypoint.sh").read_text()
    subprocess.run(["bash", "-n"], input=recipe, text=True, check=True)
    before_setup = recipe[:recipe.index('printf "nameserver')]
    assert "--check-paid-config" in before_setup
    launches = [line for line in recipe.splitlines() if "python3 recipe/origin_proxy.py" in line]
    assert len(launches) == 3
    assert all("--require-paid-config" in line for line in launches[1:])
    if port is None:
        del config["ORIGIN_GATE_HMAC_SECRET"]
    else:
        config["COSMOS_BACKEND_PORT"] = port
    config.update(PATH=os.environ["PATH"], CLOUDFLARED_TOKEN="synthetic")
    # A failed last command also exits nonzero without the recipe's exit guard.
    # Simulate continuing into setup with a harmless successful command instead.
    result = subprocess.run(
        ["bash", "-c", before_setup + "\ntrue\n"], cwd=ROOT, env=config, capture_output=True, text=True, timeout=10,
    )
    assert result.returncode != 0
    assert result.stderr.strip() == reason


@pytest.mark.parametrize("option", STRICT_OPTIONS)
@pytest.mark.parametrize("port", ["11434", "11435", "1023", "65536", "not-a-port"])
def test_cosmos_port_refused_before_setup_or_bind(config, option, port, capsys):
    config["COSMOS_BACKEND_PORT"] = port
    with pytest.raises(SystemExit, match="^COSMOS_BACKEND_PORT_INVALID$"):
        start(config, option)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("option", STRICT_OPTIONS)
@pytest.mark.parametrize("port,reason", [
    ("11435", "ORIGIN_LISTEN_PORT_CONFLICT"),
    ("-1", "ORIGIN_LISTEN_PORT_INVALID"),
    ("65536", "ORIGIN_LISTEN_PORT_INVALID"),
    ("not-a-port", "ORIGIN_LISTEN_PORT_INVALID"),
])
def test_listener_preflight_matches_server(config, option, port, reason):
    config["ORIGIN_GATE_PORT"] = port
    with pytest.raises(SystemExit, match=f"^{reason}$"):
        start(config, option)


@pytest.mark.parametrize("option", STRICT_OPTIONS)
@pytest.mark.parametrize("flag", ["--listen-port", "--cosmos-backend-port"])
def test_catalog_cloud_port_is_reserved(config, tmp_path, option, flag):
    path = tmp_path / "pins.json"
    path.write_text(json.dumps(pins()))
    with pytest.raises(SystemExit, match="^OLLAMA_CATALOG_PORT_CONFLICT$"):
        start(config, option, "--ollama-catalog", str(path), flag, "11436")


@pytest.mark.parametrize("port", ["1024", "11436", "65535"])
def test_cosmos_explicit_ports_and_text_only_compatibility(config, port, capsys):
    # A standalone text origin has no second Ollama listener.
    config.update(ORIGIN_GATE_PORT="unused", COSMOS_BACKEND_PORT="unused")
    flags = ("--listen-port", "11434", "--cosmos-backend-port", port)
    start(config, "--check-paid-config", *flags).assert_not_called()
    assert json.loads(capsys.readouterr().out) == {"paid_config": "validated"}
    server = start(config, "--require-paid-config", *flags)
    assert server.call_args.args[0] == ("127.0.0.1", 11434)
    assert server.call_args.kwargs["cosmos_backend_port"] == int(port)


@pytest.mark.parametrize("listener", [11435, -1, 65536])
def test_direct_server_rechecks_listener_before_binding(listener):
    with (
        patch.object(origin_proxy.ThreadingHTTPServer, "__init__") as bind,
        pytest.raises(origin_proxy.OriginConfigError, match="^ORIGIN_LISTEN_PORT_"),
    ):
        origin_proxy.OriginServer(
            ("127.0.0.1", listener), origin_proxy.OriginHandler, backend_port=11435,
            jwks_bytes=b"", jwks_sha256="",
        )
    bind.assert_not_called()
