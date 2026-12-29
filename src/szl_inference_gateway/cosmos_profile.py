"""Fail-closed Cosmos3 Nano production profile.

This module records the immutable model identity and the authenticated backend
contract. It does not start a model server or claim readiness by configuration
alone. A deployment must provide runtime model and revision evidence plus a
dedicated GPU lease receipt before it can be admitted.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import re
import time

COSMOS_MODEL_ID = "SZLHOLDINGS/cosmos3-nano-vlm-forge-run2"
COSMOS_MODEL_SHA = "63ca28e1c5a82a14a0213d650ae723039e435eab"
COSMOS_ROUTE = "/v1/cosmos/generate"
COSMOS_PROFILE_SCHEMA = "szl.cosmos.production-profile/v1"

_GPU_UUID = re.compile(r"GPU-[A-Za-z0-9][A-Za-z0-9._:-]{0,123}")


@dataclass(frozen=True)
class CosmosProfile:
    model_id: str = COSMOS_MODEL_ID
    model_sha: str = COSMOS_MODEL_SHA
    route: str = COSMOS_ROUTE

    def as_dict(self) -> dict[str, str]:
        return {
            "schema": COSMOS_PROFILE_SCHEMA,
            "model_id": self.model_id,
            "model_sha": self.model_sha,
            "route": self.route,
        }


def _served_ids(value: Iterable[str] | None) -> set[str]:
    if value is None or isinstance(value, (str, bytes)):
        return set()
    try:
        return {item for item in value if isinstance(item, str)}
    except TypeError:
        return set()


MAX_LEASE_SECONDS = 300


def current_lease_id(lease: object, gpu_uuid: object, now: object) -> str | None:
    """Check the scheduler record against the observed device and UTC wall clock."""
    reservation = current_reservation_id(lease, now)
    if reservation is None or not isinstance(gpu_uuid, str) or lease["gpu_uuid"] != gpu_uuid:
        return None
    return reservation


def current_reservation_id(lease: object, now: object) -> str | None:
    """Reject unusable scheduler records before discovery. No GPU match is implied."""
    if type(lease) is not dict:
        return None
    claimed = lease.get("gpu_uuid")
    if (not isinstance(claimed, str) or not _GPU_UUID.fullmatch(claimed)
            or lease.get("state") != "LEASED"
            or lease.get("owner") != "cosmos" or lease.get("dedicated") is not True
            or lease.get("busy") is not False):
        return None
    lease_id = lease.get("lease_id")
    issued, expires = lease.get("issued_at"), lease.get("expires_at")
    if (not isinstance(lease_id, str) or not lease_id.strip()
            or type(issued) is not int or type(expires) is not int
            or type(now) not in (int, float)
            or not 0 < expires - issued <= MAX_LEASE_SECONDS
            or not issued <= now < expires):
        return None
    return lease_id


def evaluate_cosmos_readiness(
    served_model_ids: Iterable[str] | None,
    *,
    backend_healthy: object,
    lease_receipt: dict[str, object] | None,
    served_model_revisions: Mapping[str, str] | None = None,
    observed_gpu_uuid: str | None = None,
) -> dict[str, object]:
    """Return a readiness decision from measured runtime evidence.

    Model identity, the pinned revision, boolean backend health, and a
    current dedicated lease on the observed GPU are all required. Missing or malformed evidence
    produces HOLD.
    """
    profile = CosmosProfile()
    served = _served_ids(served_model_ids)
    revisions = (
        dict(served_model_revisions)
        if isinstance(served_model_revisions, Mapping)
        else {}
    )
    health_ok = type(backend_healthy) is bool and backend_healthy
    model_ok = profile.model_id in served
    revision_ok = revisions.get(profile.model_id) == profile.model_sha
    lease_ok = current_lease_id(lease_receipt, observed_gpu_uuid, time.time()) is not None
    ready = bool(health_ok and model_ok and revision_ok and lease_ok)
    return {
        "schema": COSMOS_PROFILE_SCHEMA,
        "state": "READY" if ready else "HOLD",
        "reason": (
            "MODEL_HEALTH_REVISION_AND_DEDICATED_LEASE_VERIFIED"
            if ready
            else "COSMOS_MODEL_HEALTH_REVISION_OR_DEDICATED_LEASE_MISSING"
        ),
        "profile": profile.as_dict(),
        "checks": {
            "backend_healthy": health_ok,
            "model_id_served": model_ok,
            "model_revision_pinned": revision_ok,
            "dedicated_lease": bool(lease_ok),
        },
    }
