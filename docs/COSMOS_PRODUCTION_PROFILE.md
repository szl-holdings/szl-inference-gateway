# Cosmos3 Nano production profile

This profile pins the Cosmos3 Nano model revision
`SZLHOLDINGS/cosmos3-nano-vlm-forge-run2@63ca28e1c5a82a14a0213d650ae723039e435eab`.

Verify access to the pinned weights before staging the worker. The worker loads
local files only. A Hub metadata lookup cannot establish weight availability.

The authenticated backend route is `POST /v1/cosmos/generate`. It must use
the existing signed PAYMENT-CONTEXT and replay protections. A model alias,
public Space status, or free VRAM reading cannot establish readiness.

The readiness decision requires all measured facts.

1. The backend health check is the boolean value `true`.
2. The exact Cosmos model ID appears in the served model registry.
3. The served registry maps that model ID to the pinned Hub revision.
4. A lease receipt has `state=LEASED`, `owner=cosmos`,
   `dedicated=true`, `busy=false`, and a non-empty GPU UUID string.

Missing, malformed, shared, or busy evidence returns `HOLD`. The profile helper
does not start a server, bypass payment authorization, or promote a shared GPU.
