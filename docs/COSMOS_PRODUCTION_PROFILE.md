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
   `dedicated=true`, `busy=false`, and a nonblank `lease_id`.
5. The scheduler GPU UUID matches the independently observed device UUID.
   Pass `observed_gpu_uuid` from the device, never from the lease itself.
   Omitting this keyword keeps the result on hold.
6. Integer UTC seconds satisfy `issued_at <= now < expires_at` with at
   most 300 seconds between issue and expiry. Use a fresh scheduler
   record on each check. Only the receiver verifies its trusted mount
   and the unchanged lease ID across generation.

Missing, malformed, shared, or busy evidence returns `HOLD`. The profile helper
does not start a server, bypass payment authorization, or promote a shared GPU.
