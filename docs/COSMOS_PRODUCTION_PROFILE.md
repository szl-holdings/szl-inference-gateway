# Cosmos3 Nano production profile

This profile pins the public Cosmos3 Nano model revision
`SZLHOLDINGS/cosmos3-nano-vlm-forge-run2@63ca28e1c5a82a14a0213d650ae723039e435eab`.

The authenticated backend route is `POST /v1/cosmos/generate`. It must use
the existing signed PAYMENT-CONTEXT and replay protections. A model alias,
public Space status, or free VRAM reading cannot establish readiness.

The readiness decision requires all three measured facts.

1. The backend health check passes.
2. The exact Cosmos model ID appears in the served model registry.
3. A dedicated GPU lease receipt names the Cosmos owner and GPU UUID.

The profile helper returns HOLD when any fact is absent. It does not start a
server, bypass payment authorization, or treat a shared GPU as a dedicated
lease.
