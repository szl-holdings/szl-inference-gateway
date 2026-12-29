import unittest
from unittest.mock import patch

from szl_inference_gateway.cosmos_profile import (
    COSMOS_MODEL_ID,
    COSMOS_MODEL_SHA,
    COSMOS_ROUTE,
    evaluate_cosmos_readiness,
)


def lease(**overrides):
    value = {
        "state": "LEASED",
        "gpu_uuid": "GPU-1234",
        "owner": "cosmos",
        "dedicated": True,
        "busy": False,
        "issued_at": 100,
        "expires_at": 400,
        "lease_id": "test-only",
    }
    value.update(overrides)
    return value


def revisions(value=COSMOS_MODEL_SHA):
    return {COSMOS_MODEL_ID: value}


class CosmosProfileTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("szl_inference_gateway.cosmos_profile.time.time", return_value=150.5))

    def test_profile_is_pinned(self):
        self.assertEqual(len(COSMOS_MODEL_SHA), 40)
        self.assertEqual(COSMOS_ROUTE, "/v1/cosmos/generate")
        self.assertIn("/", COSMOS_MODEL_ID)

    def test_missing_runtime_evidence_holds(self):
        result = evaluate_cosmos_readiness(
            None,
            observed_gpu_uuid="GPU-1234",
            backend_healthy=True,
            lease_receipt=None,
            served_model_revisions=None,
        )
        self.assertEqual(result["state"], "HOLD")
        self.assertFalse(result["checks"]["model_id_served"])
        self.assertFalse(result["checks"]["model_revision_pinned"])
        self.assertFalse(result["checks"]["dedicated_lease"])

    def test_wrong_lease_holds(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID],
            observed_gpu_uuid="GPU-1234",
            backend_healthy=True,
            lease_receipt=lease(owner="other"),
            served_model_revisions=revisions(),
        )
        self.assertEqual(result["state"], "HOLD")

    def test_shared_or_busy_lease_holds(self):
        for override in ({"dedicated": False}, {"busy": True}):
            with self.subTest(override=override):
                result = evaluate_cosmos_readiness(
                    [COSMOS_MODEL_ID],
                    observed_gpu_uuid="GPU-1234",
                    backend_healthy=True,
                    lease_receipt=lease(**override),
                    served_model_revisions=revisions(),
                )
                self.assertEqual(result["state"], "HOLD")

    def test_wrong_revision_holds(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID],
            observed_gpu_uuid="GPU-1234",
            backend_healthy=True,
            lease_receipt=lease(),
            served_model_revisions=revisions("0" * 40),
        )
        self.assertEqual(result["state"], "HOLD")

    def test_malformed_evidence_holds(self):
        result = evaluate_cosmos_readiness(
            None,
            observed_gpu_uuid="GPU-1234",
            backend_healthy="true",
            lease_receipt=lease(gpu_uuid=True),
            served_model_revisions=[],
        )
        self.assertEqual(result["state"], "HOLD")
        self.assertFalse(result["checks"]["backend_healthy"])

    def test_incomplete_or_stale_lease_holds(self):
        cases = [
            lease(issued_at=151), lease(expires_at=150), lease(expires_at=401),
            lease(lease_id=" "), lease(dedicated=1), lease(busy=0), lease(issued_at=True),
            lease(expires_at=200.0), lease(gpu_uuid="GPU-other"),
        ]
        for field in lease():
            row = lease()
            del row[field]
            cases.append(row)
        for row in cases:
            with self.subTest(row=row):
                result = evaluate_cosmos_readiness(
                    [COSMOS_MODEL_ID], backend_healthy=True, lease_receipt=row,
                    served_model_revisions=revisions(), observed_gpu_uuid="GPU-1234",
                )
                self.assertEqual(result["state"], "HOLD")
                self.assertFalse(result["checks"]["dedicated_lease"])

    def test_no_independent_device_holds(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID], backend_healthy=True, lease_receipt=lease(),
            served_model_revisions=revisions(),
        )
        self.assertEqual(result["state"], "HOLD")

    def test_all_measured_gates_ready(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID],
            observed_gpu_uuid="GPU-1234",
            backend_healthy=True,
            lease_receipt=lease(),
            served_model_revisions=revisions(),
        )
        self.assertEqual(result["state"], "READY")
        self.assertEqual(result["profile"]["model_sha"], COSMOS_MODEL_SHA)


if __name__ == "__main__":
    unittest.main()
