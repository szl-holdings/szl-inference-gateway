"""Image lock and renderer contracts, independent of Docker or a provider."""
import copy
import json
import runpy
import tomllib
from pathlib import Path

import pytest

from szl_inference_gateway.split_pod import render

ROOT = Path(__file__).resolve().parents[1]
requirements = runpy.run_path(str(ROOT / "recipe" / "image_requirements.py"))["requirements"]


def test_image_pins_only_shadow_runtime():
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    output = requirements(lock)
    assert [line.split("==")[0] for line in output.splitlines()] == [
        "cffi", "cryptography", "pycparser", "pyjwt",
    ]
    assert all(" --hash=sha256:" in line for line in output.splitlines())
    assert "://" not in output
    lock["package"].reverse()
    assert requirements(lock) == output


@pytest.mark.parametrize("mutation", ["registry", "wheel", "digest", "extra", "version", "duplicate"])
def test_image_lock_rejects_drift(mutation):
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    jwt = next(p for p in lock["package"] if p["name"] == "pyjwt")
    if mutation == "registry":
        jwt["source"] = {"registry": "https://example.invalid/simple"}
    elif mutation == "wheel":
        jwt["wheels"] = []
    elif mutation == "digest":
        jwt["wheels"][0]["hash"] = "sha256:short"
    elif mutation == "extra":
        jwt["dependencies"] = [{"name": "pillow"}]
    elif mutation == "version":
        jwt["version"] = "1 --no-deps"
    else:
        lock["package"].append(copy.deepcopy(jwt))
    with pytest.raises(ValueError):
        requirements(lock)


def test_gateway_image_uses_exact_pod_command():
    dockerfile = (ROOT / "recipe" / "Dockerfile.split").read_text()
    pod = render("example.com/ollama@sha256:" + "1" * 64, "example.com/origin@sha256:" + "2" * 64)
    gateway = next(c for c in pod["spec"]["containers"] if c["name"] == "gateway")
    assert [json.loads(line[4:]) for line in dockerfile.splitlines() if line.startswith("CMD ")] == [
        gateway["command"]
    ]
    assert "\nUSER 10001:10001\n" in dockerfile
    assert "\nENTRYPOINT " not in dockerfile
