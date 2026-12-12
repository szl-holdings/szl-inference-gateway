# Cosmos3 Nano serving contract

The origin proxy exposes `POST /v1/cosmos/generate` only when the request has the same signed `PAYMENT-CONTEXT`, pinned JWKS, exact audience, amount, timing, and replay checks used by the existing paid route.

The request is forwarded to a separately pinned loopback Ray Serve port from `COSMOS_BACKEND_PORT`. The backend contract is the Cosmos framework Ray Serve API at `/generate`. The port is optional for existing text deployments and a missing port returns `503 COSMOS_BACKEND_UNCONFIGURED`.

The served model must be `SZLHOLDINGS/cosmos3-nano-vlm-forge-run2@63ca28e1c5a82a14a0213d650ae723039e435eab`. A model listing, Space HTTP status, or shared GPU free memory does not qualify the service. A dedicated lease receipt and an authenticated bounded generation receipt are required before production promotion.
