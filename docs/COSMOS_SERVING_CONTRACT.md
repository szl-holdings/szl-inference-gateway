# Cosmos3 Nano serving contract

The origin proxy exposes `POST /v1/cosmos/generate` only when the request has the same signed `PAYMENT-CONTEXT`, pinned JWKS, exact audience, amount, timing, and replay checks used by the existing paid route.

The request is forwarded to a separately pinned loopback Ray Serve port from `COSMOS_BACKEND_PORT`. The backend contract is the Cosmos framework Ray Serve API at `/generate`. The port is optional for existing text deployments and a missing port returns `503 COSMOS_BACKEND_UNCONFIGURED`.

The served model must be `SZLHOLDINGS/cosmos3-nano-vlm-forge-run2@63ca28e1c5a82a14a0213d650ae723039e435eab`. A model listing, Space HTTP status, or shared GPU free memory does not qualify the service. A dedicated lease receipt and an authenticated bounded generation receipt are required before production promotion.

## Bounded generation

After payment authorization the origin requires application/json containing only
`image_b64` (canonical base64 PNG or JPEG up to 640 KiB decoded), a trimmed
nonempty `prompt` of at most 1024 characters and an integer `max_new_tokens`
from 1 through 48. The worker must decode the image under a pixel limit and
enforce the requested generation budget. The origin checks the file signature
and size before forwarding. The request contains no remote media reference.

The loopback backend returns HTTP 200 application/json with only `model`,
`revision`, `answer`, and `fallback`. The first two must match the immutable
profile and the answer must be nonempty and at most 4096 characters.
Only the JSON boolean false is accepted for fallback. Rejected responses do
not relay upstream content. A payment context is consumed before input
validation, so a rejected request cannot be retried with the same context.
The integration test uses an ephemeral issuer and an isolated loopback fixture.
No test provides deployment, real generation or lease evidence.
