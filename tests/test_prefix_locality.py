"""Shadow prefix-locality record, whole-process KV cap and Cosmos lease-deadline admission."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "recipe"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from szl_inference_gateway import prefix_locality as pl  # noqa: E402
from szl_inference_gateway.cosmos_profile import (  # noqa: E402
    COSMOS_MODEL_ID,
    COSMOS_MODEL_SHA,
    evaluate_cosmos_readiness,
)

MODEL = "a" * 64
TOK = "b" * 64
PREFIX = "c" * 64
GIB = 2**30


def observation(**over):
    obs = {
        "request": {
            "model_sha256": MODEL,
            "tokenizer_sha256": TOK,
            "boot_id": "boot-1",
            "prefix_sha256": PREFIX,
            "prompt_tokens": 100,
            "output_tokens": 20,
        },
        "prefill_ms_per_token": 2,
        "decode_ms_per_token": 3,
        "queue_ms_lower": 1,
        "queue_ms_upper": 9,
        "witness": {
            "model_sha256": MODEL,
            "tokenizer_sha256": TOK,
            "boot_id": "boot-1",
            "prefix_sha256": PREFIX,
            "claimed_prefix_tokens": 40,
        },
    }
    obs.update(over)
    return obs


def test_checked_example_bound_witness():
    r = pl.locality_interval(observation())
    assert r["state"] == "RECORDED"
    assert r["credited_hit_tokens"] == 40
    assert r["optimistic_lower_ms"] == 181
    assert r["cache_free_upper_ms"] == 269
    assert r["mode"] == "SHADOW_ONLY"
    assert r["route_changes_authorized"] is False


@pytest.mark.parametrize("field", ["model_sha256", "tokenizer_sha256", "boot_id", "prefix_sha256"])
def test_unbound_witness_credits_no_hit(field):
    obs = observation()
    obs["witness"][field] = "boot-2" if field == "boot_id" else "d" * 64
    r = pl.locality_interval(obs)
    assert r["credited_hit_tokens"] == 0
    assert r["reason"] == "WITNESS_IDENTITY_MISMATCH"
    assert r["optimistic_lower_ms"] == 261
    assert r["cache_free_upper_ms"] == 269  # upper bound never depends on hits


def test_missing_or_malformed_witness_credits_no_hit():
    obs = observation()
    del obs["witness"]
    assert pl.locality_interval(obs)["credited_hit_tokens"] == 0
    obs = observation()
    obs["witness"]["claimed_prefix_tokens"] = 101
    assert pl.locality_interval(obs)["credited_hit_tokens"] == 0
    obs = observation()
    obs["witness"]["extra"] = 1
    assert pl.locality_interval(obs)["credited_hit_tokens"] == 0


@pytest.mark.parametrize(
    "over,reason",
    [
        ({"prefill_ms_per_token": float("nan")}, "RATE_ESTIMATE_INVALID"),
        ({"decode_ms_per_token": -1}, "RATE_ESTIMATE_INVALID"),
        ({"prefill_ms_per_token": True}, "RATE_ESTIMATE_INVALID"),
        ({"queue_ms_lower": 10, "queue_ms_upper": 9}, "QUEUE_BOUNDS_INVALID"),
        ({"queue_ms_upper": float("inf")}, "QUEUE_BOUNDS_INVALID"),
    ],
)
def test_invalid_estimates_are_unavailable(over, reason):
    r = pl.locality_interval(observation(**over))
    assert r["state"] == "UNAVAILABLE" and r["reason"] == reason


def test_unknown_output_tokens_unavailable():
    obs = observation()
    del obs["request"]["output_tokens"]
    r = pl.locality_interval(obs)
    assert r["state"] == "UNAVAILABLE" and r["reason"] == "OUTPUT_TOKENS_UNKNOWN"
    assert pl.locality_interval(None)["state"] == "UNAVAILABLE"


def test_kv_token_bytes_checked_example():
    assert pl.kv_token_bytes(2, 1, 64, "fp16") == 512


def test_whole_process_cap_boundary():
    # 512 bytes/token * 4,194,304 tokens = exactly 2 GiB of KV.
    kw = dict(layers=2, kv_heads=1, head_dim=64, kv_dtype="fp16", tokens_per_request=(2 * GIB) // 512)
    exact = pl.kv_cap_record(weights_bytes=20 * GIB, workspace_bytes=4 * GIB, reserve_bytes=2 * GIB, **kw)
    assert exact["state"] == "WITHIN_CAP" and exact["total_bytes"] == 28 * GIB
    over = pl.kv_cap_record(weights_bytes=20 * GIB, workspace_bytes=4 * GIB, reserve_bytes=2 * GIB + 1, **kw)
    assert over["state"] == "HOLD" and over["reason"] == "WHOLE_PROCESS_EXCEEDS_CAP"
    unknown = pl.kv_cap_record(weights_bytes=None, workspace_bytes=0, reserve_bytes=0, **kw)
    assert unknown["state"] == "HOLD"
    assert exact["prefix_reuse_credited"] is False and exact["cap_scope"] == "whole_process"


def ready():
    with patch("szl_inference_gateway.cosmos_profile.time.time", return_value=1000):
        return evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID], backend_healthy=True,
            lease_receipt=lease(), observed_gpu_uuid="GPU-1234",
            served_model_revisions={COSMOS_MODEL_ID: COSMOS_MODEL_SHA},
        )


def lease(**over):
    value = {"state": "LEASED", "owner": "cosmos", "dedicated": True, "busy": False,
             "issued_at": 800, "expires_at": 1001, "lease_id": "l1", "gpu_uuid": "GPU-1234"}
    value.update(over)
    return value


def test_readiness_fixture_is_ready():
    assert ready()["state"] == "READY"


def test_lease_deadline_admits_when_upper_fits():
    # now = 1000.5 s, expires 1001 s => 500 ms remaining; U = 269 ms.
    r = pl.lease_deadline_admission(ready(), lease(), observation(), now=1000.5)
    assert r["state"] == "ADMIT"
    assert r["cache_free_upper_ms"] == 269
    assert r["lease_remaining_ms"] == pytest.approx(500)
    assert r["lease_extended"] is False


def test_lease_deadline_holds_when_upper_exceeds_remaining():
    # 100 ms remaining < 269 ms.
    r = pl.lease_deadline_admission(ready(), lease(), observation(), now=1000.9)
    assert r["state"] == "HOLD" and r["reason"] == "UPPER_ESTIMATE_EXCEEDS_LEASE_REMAINING"


def test_lease_deadline_uses_cache_free_upper_bound():
    # Credited hits lower L but never U: remaining between L and U must HOLD.
    obs = observation()
    r = pl.lease_deadline_admission(ready(), lease(), obs, now=1000.8)  # 200 ms remaining
    assert r["state"] == "HOLD"


@pytest.mark.parametrize(
    "lease_over,now,reason",
    [
        ({}, 1001, "LEASE_NOT_ACTIVE"),
        ({}, 799, "LEASE_NOT_ACTIVE"),
        ({"expires_at": 1200}, 1000, "LEASE_WINDOW_INVALID"),  # > 300 s window
        ({"expires_at": 1001.0}, 1000, "LEASE_WINDOW_INVALID"),
        ({"dedicated": False}, 1000, "LEASE_NOT_DEDICATED"),
        ({"busy": True}, 1000, "LEASE_NOT_DEDICATED"),
        ({"lease_id": " "}, 1000, "LEASE_IDENTITY_INVALID"),
        ({"gpu_uuid": "GPU-"}, 1000, "LEASE_IDENTITY_INVALID"),
    ],
)
def test_lease_rules_not_weakened(lease_over, now, reason):
    r = pl.lease_deadline_admission(ready(), lease(**lease_over), observation(), now=now)
    assert r["state"] == "HOLD" and r["reason"] == reason


def test_missing_lease_holds():
    assert pl.lease_deadline_admission(ready(), None, observation(), now=1000)["reason"] == "LEASE_MISSING"


def test_not_ready_stays_hold():
    hold = evaluate_cosmos_readiness([], backend_healthy=False, lease_receipt=None)
    r = pl.lease_deadline_admission(hold, lease(), observation(), now=1000)
    assert r["state"] == "HOLD" and r["reason"] == "READINESS_NOT_READY"


def test_missing_estimates_hold():
    obs = observation()
    del obs["request"]["output_tokens"]
    assert pl.lease_deadline_admission(ready(), lease(), obs, now=1000)["state"] == "HOLD"
    obs = observation(queue_ms_upper=float("nan"))
    assert pl.lease_deadline_admission(ready(), lease(), obs, now=1000)["state"] == "HOLD"


def test_shadow_observe_never_raises():
    seen = []
    pl.shadow_observe(observation(), seen.append)
    assert seen[0]["optimistic_lower_ms"] == 181

    def boom(_record):
        raise RuntimeError("sink down")

    pl.shadow_observe(observation(), boom)
    pl.shadow_observe(object(), seen.append)


# --------------------------------------------------------------------------- #
# Proxy hook: observer failures never change the response or the single forward #
# --------------------------------------------------------------------------- #
from origin_binding_helper import sign_binding  # noqa: E402
from test_origin_proxy_ssrf import _ask, proxy_pair  # noqa: E402,F401


def _paid(proxy_pair, headers_extra=None):
    proxy, backend, dials, token, client = proxy_pair
    headers = {"Connection": "close", "Content-Type": "application/json", "PAYMENT-CONTEXT": token}
    path, body = "/v1/chat/completions", b'{"messages":[]}'
    headers = sign_binding(headers, path=path, body=body)
    headers.update(headers_extra or {})
    return _ask(client, proxy.server_address[1], "POST", path, body, headers)


def test_shadow_rejects_unbound_token_before_observing_or_forwarding(proxy_pair, monkeypatch, tmp_path):
    proxy, backend, dials, token, client = proxy_pair
    records = []
    proxy.prefix_locality_sink = records.append
    obs_file = tmp_path / "obs.json"
    obs_file.write_text(json.dumps(observation()), encoding="utf-8")
    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(obs_file))
    headers = {"Connection": "close", "Content-Type": "application/json", "PAYMENT-CONTEXT": token}
    status, body = _ask(client, proxy.server_port, "POST", "/v1/chat/completions", b'{"messages":[]}', headers)
    assert status == 403
    assert json.loads(body)["admission"]["reason"] == "ORIGIN_BODY_SHA256_MISSING"
    assert records == [] and backend.seen == [] and dials == []

    # Rejection must leave the genuine fixture token available for one signed request.
    status, _ = _paid(proxy_pair)
    assert status == 200
    assert len(records) == len(backend.seen) == len(dials) == 1
    status, _ = _paid(proxy_pair)
    assert status == 403
    assert len(records) == len(backend.seen) == len(dials) == 1


def test_shadow_hook_disabled_by_default_and_failures_do_not_change_forward(proxy_pair, monkeypatch, tmp_path):
    proxy, backend, dials, token, client = proxy_pair
    monkeypatch.delenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", raising=False)
    base_status, base_body = _paid(proxy_pair)
    assert base_status == 200
    assert len(backend.seen) == 1

    def fresh_replay_window():
        # Each paid token is single-use; reset the replay cache so every call is a fresh admission.
        proxy.replay_cache = type(proxy.replay_cache)()

    records = []
    proxy.prefix_locality_sink = records.append
    obs_file = tmp_path / "obs.json"
    obs_file.write_text(json.dumps(observation()), encoding="utf-8")
    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(obs_file))
    fresh_replay_window()
    status, body = _paid(proxy_pair)
    assert (status, body) == (base_status, base_body)
    assert len(backend.seen) == 2
    assert records and records[0]["optimistic_lower_ms"] == 181

    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(tmp_path / "missing.json"))
    fresh_replay_window()
    status, body = _paid(proxy_pair)
    assert (status, body) == (base_status, base_body)
    assert len(backend.seen) == 3

    def boom(_record):
        raise RuntimeError("observer down")

    proxy.prefix_locality_sink = boom
    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(obs_file))
    fresh_replay_window()
    status, body = _paid(proxy_pair)
    assert (status, body) == (base_status, base_body)
    assert len(backend.seen) == 4
    assert [d for d in dials] == [("127.0.0.1", 11435)] * len(dials)


def test_shadow_hook_does_not_bypass_payment_gate(proxy_pair, monkeypatch, tmp_path):
    proxy, backend, dials, token, client = proxy_pair
    obs_file = tmp_path / "obs.json"
    obs_file.write_text(json.dumps(observation()), encoding="utf-8")
    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(obs_file))
    status, _ = _ask(client, proxy.server_address[1], "POST", "/v1/chat/completions", b"{}", {"Connection": "close"})
    assert status == 403
    assert backend.seen == []


def test_invalid_cap_holds():
    kw = dict(layers=2, kv_heads=1, head_dim=64, kv_dtype="fp16", tokens_per_request=10)
    for cap in (float("inf"), -1, 0, True, "28"):
        r = pl.kv_cap_record(weights_bytes=1, workspace_bytes=1, reserve_bytes=1, cap_bytes=cap, **kw)
        assert r["state"] == "HOLD" and r["reason"] == "CAP_INVALID"


def test_huge_now_holds_instead_of_raising():
    r = pl.lease_deadline_admission(ready(), lease(), observation(), now=10**1000)
    assert r["state"] == "HOLD"


def test_shadow_fifo_does_not_stall_forward(proxy_pair, monkeypatch, tmp_path):
    import os
    proxy, backend, dials, token, client = proxy_pair
    fifo = tmp_path / "obs.fifo"
    os.mkfifo(fifo)
    monkeypatch.setenv("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE", str(fifo))
    status, _ = _paid(proxy_pair)
    assert status == 200
    assert len(backend.seen) == 1
