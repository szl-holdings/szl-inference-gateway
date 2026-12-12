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

COSMOS_MODEL_ID = "SZLHOLDINGS/cosmos3-nano-vlm-forge-run2"
COSMOS_MODEL_SHA = "63ca28e1c5a82a14a0213d650ae723039e435eab"
COSMOS_ROUTE = "/v1/cosmos/generate"
COSMOS_PROFILE_SCHEMA = "szl.cosmos.production-profile/v1"

_GPU_UUID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{2,127}$")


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


def _valid_gpu_uuid(value: object) -> bool:
    return isinstance(value, str) and bool(_GPU_UUID.fullmatch(value))


def evaluate_cosmos_readiness(
    served_model_ids: Iterable[str] | None,
    *,
    backend_healthy: object,
    lease_receipt: Mapping[str, object] | None,
    served_model_revisions: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Return a readiness decision from measured runtime evidence.

    Model identity, the pinned revision, boolean backend health, and a
    dedicated non-busy lease are all required. Missing or malformed evidence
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
    lease_ok = (
        isinstance(lease_receipt, Mapping)
        and lease_receipt.get("state") == "LEASED"
        and lease_receipt.get("owner") == "cosmos"
        and lease_receipt.get("dedicated") is True
        and lease_receipt.get("busy") is False
        and _valid_gpu_uuid(lease_receipt.get("gpu_uuid"))
    )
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
