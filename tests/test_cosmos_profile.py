import unittest

from szl_inference_gateway.cosmos_profile import (
    COSMOS_MODEL_ID,
    COSMOS_MODEL_SHA,
    COSMOS_ROUTE,
    evaluate_cosmos_readiness,
)


class CosmosProfileTests(unittest.TestCase):
    def test_profile_is_pinned(self):
        self.assertEqual(len(COSMOS_MODEL_SHA), 40)
        self.assertEqual(COSMOS_ROUTE, "/v1/cosmos/generate")
        self.assertIn("/", COSMOS_MODEL_ID)

    def test_missing_runtime_evidence_holds(self):
        result = evaluate_cosmos_readiness([], backend_healthy=True, lease_receipt=None)
        self.assertEqual(result["state"], "HOLD")
        self.assertFalse(result["checks"]["model_id_served"])
        self.assertFalse(result["checks"]["dedicated_lease"])

    def test_wrong_lease_holds(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID],
            backend_healthy=True,
            lease_receipt={"state": "LEASED", "gpu_uuid": "gpu-1", "owner": "other"},
        )
        self.assertEqual(result["state"], "HOLD")

    def test_all_measured_gates_ready(self):
        result = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID],
            backend_healthy=True,
            lease_receipt={"state": "LEASED", "gpu_uuid": "gpu-1", "owner": "cosmos"},
        )
        self.assertEqual(result["state"], "READY")
        self.assertEqual(result["profile"]["model_sha"], COSMOS_MODEL_SHA)


if __name__ == "__main__":
    unittest.main()
