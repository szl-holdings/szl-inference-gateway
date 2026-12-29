"""Render an unexposed, three-container mixed origin and check its private readiness."""

from __future__ import annotations

import argparse
import http.client
import json
import re

from .ollama_catalog import _object


def _image(value):
    # Only untagged, lowercase repository names at a full manifest digest.
    pattern = r"[a-z0-9]+(?:[.-][a-z0-9]+)*(?::[1-9][0-9]{0,4})?(?:/[a-z0-9]+(?:[._-][a-z0-9]+)*)+"
    if (not isinstance(value, str) or len(value) > 330
            or not re.fullmatch(pattern + r"@sha256:[0-9a-f]{64}", value)
            or value.endswith("0" * 64)):
        raise ValueError("expected repository/image@sha256:<nonzero lowercase manifest digest>")
    return value


def _env(name, value):
    return {"name": name, "value": value}


def _container(name, image, command, env, mounts, gpu=False):
    resources = {"limits": {"nvidia.com/gpu": "1"}} if gpu else {}
    return {
        "name": name,
        "image": _image(image),
        "command": command,
        "env": env,
        "resources": resources,
        "securityContext": {
            "readOnlyRootFilesystem": True,
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
        "volumeMounts": mounts + [{"name": name + "-tmp", "mountPath": "/tmp"}],
    }


def render(ollama_image: str, gateway_image: str) -> dict:
    home = _env("HOME", "/home/ollama")
    models = _env("OLLAMA_MODELS", "/home/ollama/.ollama/models")
    local_mounts = [
        {"name": "local-ollama", "mountPath": "/home/ollama/.ollama"},
    ]
    cloud_mounts = [
        {"name": "cloud-ollama", "mountPath": "/home/ollama/.ollama"},
    ]
    gateway_mounts = [
        {"name": "pins", "mountPath": "/pins", "readOnly": True},
        {"name": "ledger", "mountPath": "/ledger"},
        {"name": "jwks", "mountPath": "/jwks", "readOnly": True},
    ]
    secret_env = [
        {
            "name": name,
            "valueFrom": {
                "secretKeyRef": {"name": "paid-origin", "key": name}
            },
        }
        for name in ("PAYMENT_CONTEXT_JWKS_SHA256", "ORIGIN_GATE_HMAC_SECRET")
    ]
    pod = {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "szl-mixed-origin"},
        "spec": {
            "automountServiceAccountToken": False,
            "hostNetwork": False,
            "hostIPC": False,
            "hostPID": False,
            "enableServiceLinks": False,
            "restartPolicy": "Always",
            "securityContext": {
                "runAsNonRoot": True, "runAsUser": 10001, "runAsGroup": 10001,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [
                _container(
                    "local",
                    ollama_image,
                    ["ollama", "serve"],
                    [
                        home, models,
                        _env("OLLAMA_HOST", "127.0.0.1:11435"),
                        _env("OLLAMA_NO_CLOUD", "1"),
                    ],
                    local_mounts,
                    gpu=True,
                ),
                _container(
                    "cloud",
                    ollama_image,
                    ["ollama", "serve"],
                    [home, models, _env("OLLAMA_HOST", "127.0.0.1:11436")],
                    cloud_mounts,
                ),
                _container(
                    "gateway",
                    gateway_image,
                    [
                        "python3", "-B", "recipe/origin_proxy.py",
                        "--backend-port", "11435",
                        "--ollama-profile", "mixed",
                        "--ollama-catalog", "/pins/catalog.json",
                        "--require-paid-config", "--require-ready-catalog",
                        "--replay-db", "/ledger/paid.sqlite",
                    ],
                    [
                        _env("PYTHONDONTWRITEBYTECODE", "1"),
                        _env("ORIGIN_GATE_HOST", "127.0.0.1"),
                        _env("ORIGIN_GATE_PORT", "11434"),
                        _env("PAYMENT_CONTEXT_JWKS_FILE", "/jwks/keys.json"),
                        *secret_env,
                    ],
                    gateway_mounts,
                ),
            ],
            "volumes": [
                {"name": "local-ollama", "persistentVolumeClaim": {"claimName": "local-ollama"}},
                {"name": "cloud-ollama", "persistentVolumeClaim": {"claimName": "cloud-ollama"}},
                {"name": "pins", "configMap": {"name": "approved-eight"}},
                {"name": "ledger", "persistentVolumeClaim": {"claimName": "origin-replay"}},
                {"name": "jwks", "secret": {"secretName": "paid-jwks"}},
                *[
                    {"name": name + "-tmp", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}}
                    for name in ("local", "cloud", "gateway")
                ],
            ],
        },
    }
    # The exec probe runs inside the shared network namespace. A kubelet HTTP
    # probe against the Pod IP could never reach a loopback-only listener.
    gateway = pod["spec"]["containers"][-1]
    gateway["readinessProbe"] = {
        "exec": {"command": ["python3", "-IB", "-m", "szl_inference_gateway.split_pod", "ready"]},
        "timeoutSeconds": 7, "periodSeconds": 10, "failureThreshold": 1,
    }
    return pod


def ready() -> bool:
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=5)
    try:
        conn.request("GET", "/readyz")
        response = conn.getresponse()
        if response.status != 200:
            return False
        content_types = response.headers.get_all("Content-Type", [])
        if len(content_types) != 1:
            return False
        media_type, *parameters = content_types[0].split(";")
        if media_type.strip().lower() != "application/json":
            return False
        if len(parameters) > 1:
            return False
        for parameter in parameters:
            name, separator, value = parameter.strip().partition("=")
            if (not separator or name.strip().lower() != "charset"
                    or value.strip().lower() not in {"utf-8", '"utf-8"'}):
                return False
        raw = response.read(4097)
        if len(raw) > 4096:
            return False
        try:
            data = _object(raw)
        except (ValueError, RecursionError):
            return False
        if not isinstance(data, dict) or set(data) != {
            "status", "scope", "profile", "catalog_ready",
            "execution_qualified", "model_count",
        }:
            return False
        return (
            data["status"] == "ok"
            and data["scope"] == "catalog_metadata_only"
            and data["profile"] == "mixed"
            and data["catalog_ready"] is True
            and data["execution_qualified"] is False
            and type(data["model_count"]) is int
            and data["model_count"] == 8
        )
    except (OSError, http.client.HTTPException):
        return False
    finally:
        conn.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    deploy = commands.add_parser("render", help="Write Pod JSON to stdout without applying it")
    deploy.add_argument("--ollama-image", required=True)
    deploy.add_argument("--gateway-image", required=True)
    commands.add_parser("ready", help="Check the local eight-ID catalog")
    args = parser.parse_args(argv)
    if args.action == "ready":
        return 0 if ready() else 1
    try:
        pod = render(args.ollama_image, args.gateway_image)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(pod, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
