"""Fail-closed Cosmos3 Nano production profile.

This module records the immutable model identity and the authenticated backend
contract. It does not start a model server or claim readiness by configuration
alone. A deployment must provide the runtime model listing and GPU lease
receipt before it can be admitted.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

COSMOS_MODEL_ID = "SZLHOLDINGS/cosmos3-nano-vlm-forge-run2"
COSMOS_MODEL_SHA = "63ca28e1c5a82a14a0213d650ae723039e435eab"
COSMOS_ROUTE = "/v1/cosmos/generate"
COSMOS_PROFILE_SCHEMA = "szl.cosmos.production-profile/v1"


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


def evaluate_cosmos_readiness(
    served_model_ids: Iterable[str],
    *,
    backend_healthy: bool,
    lease_receipt: Mapping[str, object] | None,
) -> dict[str, object]:
    """Return a readiness decision from measured runtime evidence.

    Model identity, backend health, and a dedicated lease are all required.
    Missing or malformed evidence produces HOLD.
    """
    profile = CosmosProfile()
    served = {str(model_id) for model_id in served_model_ids}
    lease_ok = (
        isinstance(lease_receipt, Mapping)
        and lease_receipt.get("state") == "LEASED"
        and lease_receipt.get("gpu_uuid")
        and lease_receipt.get("owner") == "cosmos"
    )
    model_ok = profile.model_id in served
    ready = bool(backend_healthy and model_ok and lease_ok)
    return {
        "schema": COSMOS_PROFILE_SCHEMA,
        "state": "READY" if ready else "HOLD",
        "reason": (
            "MODEL_HEALTH_AND_DEDICATED_LEASE_VERIFIED"
            if ready
            else "COSMOS_MODEL_HEALTH_OR_DEDICATED_LEASE_MISSING"
        ),
        "profile": profile.as_dict(),
        "checks": {
            "backend_healthy": bool(backend_healthy),
            "model_id_served": model_ok,
            "dedicated_lease": bool(lease_ok),
        },
    }
