"""Verify the private split deployment and its loopback-only readiness contract."""

import email.message
import http.client
import json
import subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import pytest

from szl_inference_gateway import split_pod
from szl_inference_gateway.replay_store import initialize
from test_ollama_catalog import Ollama, _ReuseServer, catalog, pins, running, tags
from test_paid_origin_preflight import config, origin_proxy, start  # noqa: F401


OLLAMA_IMAGE = "registry.example/backend/ollama@sha256:" + "a" * 64
GATEWAY_IMAGE = "registry.example/paid/origin@sha256:" + "b" * 64


def test_render_contract():
    pod = split_pod.render(OLLAMA_IMAGE, GATEWAY_IMAGE)
    spec = pod["spec"]
    assert pod["apiVersion"] == "v1" and pod["kind"] == "Pod"
    for flag in ("hostNetwork", "hostPID", "hostIPC", "automountServiceAccountToken"):
        assert spec[flag] is False
    containers = {c["name"]: c for c in spec["containers"]}
    assert set(containers) == {"local", "cloud", "gateway"}
    local, cloud, gateway = containers["local"], containers["cloud"], containers["gateway"]
    assert local["image"] == cloud["image"] == OLLAMA_IMAGE
    assert gateway["image"] == GATEWAY_IMAGE
    env = {name: {e["name"]: e for e in c["env"]} for name, c in containers.items()}
    assert env["local"]["OLLAMA_HOST"]["value"] == "127.0.0.1:11435"
    assert env["cloud"]["OLLAMA_HOST"]["value"] == "127.0.0.1:11436"
    assert env["local"]["OLLAMA_NO_CLOUD"]["value"] == "1"
    assert "OLLAMA_NO_CLOUD" not in env["cloud"]
    assert local["resources"]["limits"]["nvidia.com/gpu"] == "1"
    assert "nvidia.com/gpu" not in cloud["resources"].get("limits", {})
    volumes = {v["name"]: v for v in spec["volumes"]}
    assert not any("hostPath" in v for v in volumes.values())
    for name, c in containers.items():
        assert not c.get("ports")
        assert c["securityContext"]["allowPrivilegeEscalation"] is False
        assert c["securityContext"]["capabilities"]["drop"] == ["ALL"]
        mounts = {v["mountPath"]: v["name"] for v in c["volumeMounts"]}
        assert mounts["/tmp"] == name + "-tmp"
        if name != "gateway":
            assert c["command"] == ["ollama", "serve"]
            assert not any("valueFrom" in e for e in c["env"])
            assert set(mounts) == {"/home/ollama/.ollama", "/tmp"}
            volume = volumes[mounts["/home/ollama/.ollama"]]
            assert volume["persistentVolumeClaim"]["claimName"] == name + "-ollama"

    for key in ("ORIGIN_GATE_HMAC_SECRET", "PAYMENT_CONTEXT_JWKS_SHA256"):
        assert env["gateway"][key] == {
            "name": key, "valueFrom": {"secretKeyRef": {"name": "paid-origin", "key": key}},
        }
    assert env["gateway"]["ORIGIN_GATE_HOST"]["value"] == "127.0.0.1"
    assert env["gateway"]["ORIGIN_GATE_PORT"]["value"] == "11434"
    args = gateway["command"]
    assert args[:3] == ["python3", "-B", "recipe/origin_proxy.py"]
    assert "--require-paid-config" in args and "--require-ready-catalog" in args
    assert args[args.index("--ollama-profile") + 1] == "mixed"
    assert args[args.index("--ollama-catalog") + 1] == "/pins/catalog.json"
    assert args[args.index("--replay-db") + 1] == "/ledger/paid.sqlite"
    assert gateway["readinessProbe"]["exec"]["command"][-1] == "ready"
    assert "entrypoint.sh" not in str(pod) and "tunnel" not in str(pod).lower()


@pytest.mark.parametrize("bad", [
    None, "", "img:latest", "img@sha256:", "repo/img@sha256:" + "g" * 64,
    "repo/img@sha256:" + "0" * 64, "bad\n" + OLLAMA_IMAGE, "repo/img:latest@sha256:" + "b" * 64,
])
def test_reject_invalid_images(bad):
    with pytest.raises(ValueError):
        split_pod.render(bad, GATEWAY_IMAGE)
    with pytest.raises(ValueError):
        split_pod.render(OLLAMA_IMAGE, bad)


BODY = (b'{"status":"ok","scope":"catalog_metadata_only","profile":"mixed",'
        b'"catalog_ready":true,"execution_qualified":false,"model_count":8}')


@pytest.mark.parametrize("status,body,media,ok", [
    (200, BODY, ["application/json; charset=utf-8"], True),
    (200, BODY.replace(b'"mixed"', b'"full"'), ["application/json"], False),
    (200, BODY.replace(b'count":8', b'count":8.0'), ["application/json"], False),
    (200, BODY.replace(b'true', b'1'), ["application/json"], False),
    (200, BODY.replace(b'false', b'true'), ["application/json"], False),
    (503, BODY, ["application/json"], False),
    (200, b"bad{", ["application/json"], False),
    (200, b'{"status":"bad",' + BODY[1:], ["application/json"], False),
    (200, BODY + b" " * 4096, ["application/json"], False),
    (200, BODY, ["text/plain"], False),
    (200, BODY, ["application/json"] * 2, False),
])
def test_ready(status, body, media, ok):
    with patch.object(http.client, "HTTPConnection") as factory:
        conn = factory.return_value
        response = conn.getresponse.return_value
        response.status = status
        response.headers = email.message.Message()
        for value in media:
            response.headers["Content-Type"] = value
        response.read.return_value = body[:4097]
        assert split_pod.ready() is ok
        factory.assert_called_once_with("127.0.0.1", 11434, timeout=5)
        conn.request.assert_called_once_with("GET", "/readyz")
        conn.close.assert_called_once_with()


@pytest.mark.parametrize("name", ["ORIGIN_OLLAMA_CATALOG_FILE", "ORIGIN_OLLAMA_PROFILE"])
def test_legacy_recipe_declines_catalog_before_side_effects(name):
    path = Path(__file__).resolve().parents[1] / "recipe" / "entrypoint.sh"
    prefix = path.read_text().split("export HOME=", 1)[0]
    result = subprocess.run(["bash", "-c", prefix], env={name: "mixed"}, capture_output=True, text=True)
    assert result.returncode != 0
    assert result.stderr.strip() == "SPLIT_CATALOG_REQUIRES_SEPARATE_ORIGIN"


def test_strict_launch_and_running_readiness(config, tmp_path):
    # CI only. Real loopback sockets, synthetic Ollama inventories and signing configuration.
    pinfile = tmp_path / "pins.json"
    pinfile.write_text(json.dumps(pins()))
    ledger = tmp_path / "paid.sqlite"
    initialize(ledger)
    args = ["--require-ready-catalog", "--ollama-profile", "mixed", "--ollama-catalog", str(pinfile)]
    with pytest.raises(SystemExit, match="MIXED_ORIGIN_CONFIG_REQUIRED"):
        start(config, *args)
    args.extend(["--require-paid-config", "--replay-db", str(ledger)])
    with ExitStack() as stack:
        servers = {}
        for pin in (catalog.LOCAL, catalog.CLOUD):
            backend = _ReuseServer(("127.0.0.1", pin.port), Ollama)
            backend.seen, backend.location, backend.status = [], None, 200
            backend.rows = tags(pin)
            servers[pin] = stack.enter_context(running(backend))
        for pin, backend in servers.items():
            backend.rows = []
            with pytest.raises(SystemExit, match="OLLAMA_MODEL_PIN_UNAVAILABLE"):
                start(config, *args)
            backend.rows = tags(pin)
        launch = start(config, *args)
        host, handler = launch.call_args.args
        origin = origin_proxy.OriginServer(host, handler, **launch.call_args.kwargs)
        stack.enter_context(running(origin))
        assert split_pod.ready()
        for pin, backend in servers.items():
            backend.rows = []
            assert not split_pod.ready()
            backend.rows = tags(pin)
            assert split_pod.ready()
