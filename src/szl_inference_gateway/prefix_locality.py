"""Shadow prefix-locality interval record, whole-process KV cap, and Cosmos lease-deadline check.

Observer-only. Nothing in this module authorizes inference, selects a backend,
changes a route, or forwards a request. It produces records that describe what
a prefix-aware router *could* have estimated.

Interval math reused from szl-router router_control/kv_locality_certificate.py:

    L_i = (P - h_i) * a_i + O * b_i + q_lower     (optimistic: claimed hits credited)
    U_i =  P      * a_i + O * b_i + q_upper       (cache-free worst case; never subtracts hits)

A claimed hit h_i counts only when a witness binds the model digest, the
tokenizer digest, the backend boot id and the prefix digest of the request.
Otherwise h_i = 0. Even a bound witness is a declaration, not an attestation,
so it never lowers U_i.

KV bytes per token (szl-router szl_router/kv_admission.py):

    B_token = 2 * layers * kv_heads * head_dim * dtype_bytes

The 28 GiB visitor cap on forever-home covers the whole process, so admission
requires weights + workspace + reserve + KV <= 28 GiB, with prefix reuse NOT
credited against KV.

Units: token counts are ints; a_i and b_i are milliseconds per token; queue
bounds and L_i/U_i are milliseconds; lease issued_at/expires_at are integer
Unix seconds, as in cosmos_worker.admit.

None of this proves measured latency, cache residency, or completion before a
lease expires.
"""
from __future__ import annotations

import math
import re
from collections.abc import Mapping

from .cosmos_profile import MAX_LEASE_SECONDS, current_lease_id

SHADOW_SCHEMA = "szl.gateway.prefix-locality-shadow/v1"
LEASE_DEADLINE_SCHEMA = "szl.cosmos.lease-deadline/v1"
VISITOR_CAP_BYTES = 28 * 2**30
KV_DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1}
_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_BOOT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_WITNESS_KEYS = ("model_sha256", "tokenizer_sha256", "boot_id", "prefix_sha256", "claimed_prefix_tokens")


def _count(value: object, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= 10**9


def _bytes(value: object) -> bool:
    return type(value) is int and 0 <= value <= 2**60


def _ms(value: object, *, positive: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        v = float(value)
    except (OverflowError, ValueError):
        return False
    return math.isfinite(v) and (v > 0 if positive else v >= 0)


def witness_hit(request: Mapping[str, object], witness: object) -> tuple[int, str]:
    """Return (credited hit tokens, reason). Any unbound or malformed witness credits 0."""
    if witness is None:
        return 0, "NO_WITNESS"
    if not isinstance(witness, Mapping) or set(witness) != set(_WITNESS_KEYS):
        return 0, "WITNESS_FIELDS_INVALID"
    for key in ("model_sha256", "tokenizer_sha256", "prefix_sha256"):
        if type(witness[key]) is not str or not _DIGEST.fullmatch(witness[key]):
            return 0, "WITNESS_DIGEST_INVALID"
        if type(request.get(key)) is not str or not _DIGEST.fullmatch(request.get(key)):
            return 0, "REQUEST_DIGEST_INVALID"
    if type(witness["boot_id"]) is not str or not _BOOT.fullmatch(witness["boot_id"]):
        return 0, "WITNESS_BOOT_INVALID"
    if type(request.get("boot_id")) is not str or not _BOOT.fullmatch(request.get("boot_id")):
        return 0, "REQUEST_BOOT_INVALID"
    hit = witness["claimed_prefix_tokens"]
    if not _count(hit) or not _count(request.get("prompt_tokens"), 1) or hit > request["prompt_tokens"]:
        return 0, "WITNESS_HIT_INVALID"
    bound = all(witness[k] == request[k] for k in ("model_sha256", "tokenizer_sha256", "boot_id", "prefix_sha256"))
    if not bound:
        return 0, "WITNESS_IDENTITY_MISMATCH"
    return hit, "WITNESS_BOUND_DECLARATION_ONLY"


def locality_interval(observation: object) -> dict:
    """Shadow interval record. Invalid inputs yield state UNAVAILABLE, never an exception."""
    base = {
        "schema": SHADOW_SCHEMA,
        "mode": "SHADOW_ONLY",
        "route_changes_authorized": False,
        "execution_authorized": False,
        "cache_witness_signature_verified": False,
    }
    if not isinstance(observation, Mapping):
        return {**base, "state": "UNAVAILABLE", "reason": "OBSERVATION_MISSING"}
    request = observation.get("request")
    if not isinstance(request, Mapping):
        return {**base, "state": "UNAVAILABLE", "reason": "REQUEST_MISSING"}
    p, o = request.get("prompt_tokens"), request.get("output_tokens")
    if not _count(p, 1):
        return {**base, "state": "UNAVAILABLE", "reason": "PROMPT_TOKENS_INVALID"}
    if not _count(o):
        return {**base, "state": "UNAVAILABLE", "reason": "OUTPUT_TOKENS_UNKNOWN"}
    a, b = observation.get("prefill_ms_per_token"), observation.get("decode_ms_per_token")
    ql, qu = observation.get("queue_ms_lower"), observation.get("queue_ms_upper")
    if not (_ms(a, positive=True) and _ms(b, positive=True)):
        return {**base, "state": "UNAVAILABLE", "reason": "RATE_ESTIMATE_INVALID"}
    if not (_ms(ql) and _ms(qu)) or ql > qu:
        return {**base, "state": "UNAVAILABLE", "reason": "QUEUE_BOUNDS_INVALID"}
    hit, why = witness_hit(request, observation.get("witness"))
    lower = (p - hit) * float(a) + o * float(b) + float(ql)
    upper = p * float(a) + o * float(b) + float(qu)
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        return {**base, "state": "UNAVAILABLE", "reason": "INTERVAL_OUT_OF_BOUNDS"}
    return {
        **base,
        "state": "RECORDED",
        "reason": why,
        "prompt_tokens": p,
        "output_tokens": o,
        "credited_hit_tokens": hit,
        "optimistic_lower_ms": lower,
        "cache_free_upper_ms": upper,
    }


def kv_token_bytes(layers: object, kv_heads: object, head_dim: object, kv_dtype: object) -> int | None:
    if not (_count(layers, 1) and _count(kv_heads, 1) and _count(head_dim, 1)):
        return None
    if type(kv_dtype) is not str or kv_dtype not in KV_DTYPE_BYTES:
        return None
    return 2 * layers * kv_heads * head_dim * KV_DTYPE_BYTES[kv_dtype]


def kv_cap_record(
    *,
    weights_bytes: object,
    workspace_bytes: object,
    reserve_bytes: object,
    layers: object,
    kv_heads: object,
    head_dim: object,
    kv_dtype: object,
    tokens_per_request: object,
    concurrent_requests: object = 1,
    cap_bytes: int = VISITOR_CAP_BYTES,
) -> dict:
    """Whole-process cap check. Prefix reuse is never credited. Unknown inputs => HOLD."""
    out = {"cap_bytes": cap_bytes, "cap_scope": "whole_process", "prefix_reuse_credited": False}
    if not _bytes(cap_bytes) or cap_bytes == 0:
        return {**out, "cap_bytes": None, "state": "HOLD", "reason": "CAP_INVALID"}
    b_token = kv_token_bytes(layers, kv_heads, head_dim, kv_dtype)
    if b_token is None:
        return {**out, "state": "HOLD", "reason": "KV_SHAPE_INVALID"}
    if not (_bytes(weights_bytes) and _bytes(workspace_bytes) and _bytes(reserve_bytes)):
        return {**out, "state": "HOLD", "reason": "STATIC_MEMORY_UNKNOWN"}
    if not (_count(tokens_per_request, 1) and _count(concurrent_requests, 1)):
        return {**out, "state": "HOLD", "reason": "KV_TOKEN_CAPACITY_UNKNOWN"}
    kv = b_token * tokens_per_request * concurrent_requests
    total = weights_bytes + workspace_bytes + reserve_bytes + kv
    fits = total <= cap_bytes
    return {
        **out,
        "state": "WITHIN_CAP" if fits else "HOLD",
        "reason": "WHOLE_PROCESS_WITHIN_CAP" if fits else "WHOLE_PROCESS_EXCEEDS_CAP",
        "kv_token_bytes": b_token,
        "kv_bytes": kv,
        "total_bytes": total,
    }


def _lease_window_ok(lease: object, now: object) -> tuple[bool, str]:
    """Mirror cosmos_worker.admit's window rules without weakening them."""
    if not isinstance(lease, Mapping):
        return False, "LEASE_MISSING"
    start, end = lease.get("issued_at"), lease.get("expires_at")
    if type(start) is not int or type(end) is not int or not isinstance(now, (int, float)) or isinstance(now, bool):
        return False, "LEASE_WINDOW_INVALID"
    try:
        now_f = float(now)
    except OverflowError:
        return False, "LEASE_WINDOW_INVALID"
    if not math.isfinite(now_f):
        return False, "LEASE_WINDOW_INVALID"
    if end - start > MAX_LEASE_SECONDS or end <= start:
        return False, "LEASE_WINDOW_INVALID"
    if not start <= now < end:
        return False, "LEASE_NOT_ACTIVE"
    if not (
        lease.get("state") == "LEASED"
        and lease.get("owner") == "cosmos"
        and lease.get("dedicated") is True
        and lease.get("busy") is False
    ):
        return False, "LEASE_NOT_DEDICATED"
    if current_lease_id(lease, lease.get("gpu_uuid"), now) is None:
        return False, "LEASE_IDENTITY_INVALID"
    return True, "LEASE_ACTIVE"


def lease_deadline_admission(readiness: object, lease: object, observation: object, *, now: object) -> dict:
    """U-G: after existing readiness passes, admit only if U_i fits before lease expiry.

    U_i = q_upper + P * a_i + O * b_i (milliseconds, cache-free). Missing or
    non-finite estimates, unknown O, or an inactive/invalid lease give HOLD.
    The lease is never extended.
    """
    out = {"schema": LEASE_DEADLINE_SCHEMA, "lease_extended": False}
    if not isinstance(readiness, Mapping) or readiness.get("state") != "READY":
        return {**out, "state": "HOLD", "reason": "READINESS_NOT_READY"}
    ok, why = _lease_window_ok(lease, now)
    if not ok:
        return {**out, "state": "HOLD", "reason": why}
    interval = locality_interval(observation)
    if interval["state"] != "RECORDED":
        return {**out, "state": "HOLD", "reason": interval["reason"]}
    upper_ms = interval["cache_free_upper_ms"]
    remaining_ms = (lease["expires_at"] - float(now)) * 1000.0
    fits = upper_ms <= remaining_ms
    return {
        **out,
        "state": "ADMIT" if fits else "HOLD",
        "reason": "UPPER_ESTIMATE_FITS_LEASE" if fits else "UPPER_ESTIMATE_EXCEEDS_LEASE_REMAINING",
        "cache_free_upper_ms": upper_ms,
        "lease_remaining_ms": remaining_ms,
        "completion_before_expiry_proven": False,
    }


def shadow_observe(observation: object, sink=None) -> None:
    """Observer hook: compute the shadow record and hand it to sink; never raises."""
    try:
        record = locality_interval(observation)
    except Exception:  # observer failures must never affect the proxy
        record = {"schema": SHADOW_SCHEMA, "mode": "SHADOW_ONLY", "state": "UNAVAILABLE", "reason": "OBSERVER_ERROR"}
    if sink is not None:
        try:
            sink(record)
        except Exception:
            pass
