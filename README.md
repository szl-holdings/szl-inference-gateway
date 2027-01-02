# SZL Inference Gateway

Source and public posture checks for the **x402-metered inference gateway**, deployed on **forever-home** (local RTX PRO 6000 Blackwell), reached over Tailscale. The boot recipe now places a fail-closed signed PAYMENT-CONTEXT origin gate in front of llama-server. Per-request admission is granted only after Ed25519 JWT, exact-route, timing, amount, pinned-JWKS and replay checks pass. Live deployment evidence remains separate from this source contract.

## Historical public reachability observation (2026-11-15; not current release admission)

Previously observed from the public internet (the prior opt-in probe's request shape):

- `GET /health` → **HTTP 200** `{"status":"ok"}`
- `GET /v1/models` → **HTTP 200**, model `ternary-bonsai-2-27b-pq2_0` (26.9B parameters, GGUF `PQ2_0` quantization)
- `GET /` → **HTTP 200** llama.cpp web UI
- Unpaid `POST /v1/chat/completions` → **HTTP 402** x402 v2 payment challenge (USDC on Base, $0.02 per request)

Scope: reachability and gateway posture only. No quality, latency, SLA, or paid-receipt claim is made here.

## Architecture

```text
Public client
   |  HTTPS
   v
Cloudflare zone (a-11-oy.com)
   |- x402 monetization worker (zone-wide; payment challenge on POST routes)
   |- Cloudflare Tunnel (cloudflared; tunnel token at runtime, never committed)
          v
forever-home GPU host (local RTX PRO 6000 Blackwell, over Tailscale)
   |- origin proxy (:11434; signed PAYMENT-CONTEXT gate)
   |- llama-server (:11435 loopback only; PrismML-Eng fork, CUDA 12.8)
   |     model: Ternary-Bonsai-2-27B-PQ2_0 (7,206,168,928 bytes, from the Hugging Face Hub)
   |- supervision loop (30 s; restarts origin proxy, llama-server / cloudflared)
   |- diagnostic fallback server (:11435 loopback while llama-server is down)
```

## Why a llama.cpp fork

Mainline llama.cpp (b12359 at the time of the cutover) cannot load the `PQ2_0` quantization family. The [PrismML-Eng fork](https://github.com/PrismML-Eng/llama.cpp) exists for exactly this quant class. The recipe pins release `prism-b12128-d7b2896` (bin-linux-cuda-12.8-x64).

## Deploy

1. Use the forever-home host (local RTX PRO 6000 Blackwell), reached over Tailscale. Keep the 7.2 GB model file on local disk so it is downloaded once and reused across restarts.
2. Install the `origin-shadow` dependencies and supply `CLOUDFLARED_TOKEN`, `PAYMENT_CONTEXT_JWKS_FILE`, `PAYMENT_CONTEXT_JWKS_SHA256` and `ORIGIN_GATE_HMAC_SECRET` through the runtime secret manager. The last value must match the deployed guard and contain at least 32 UTF-8 bytes. The JWKS file must be injected by the platform and its digest must be independently recorded. **Never commit tokens, keys or JWKS bytes**.
3. Container command: `bash -lc recipe/entrypoint.sh`.

The recipe's boot order is the load-bearing part: **model first, server second.** Nothing serves until the full model file is on disk and verified (resume + retry; exact size and pinned sha256 at a pinned Hub revision; HTTP errors never written into the file), the server binary comes from the pinned fork release, all CUDA shared objects are copied onto the loader path next to the binary, and a 30 s supervision loop restarts whatever dies. If the inference server cannot come up, a diagnostic JSON server parks on the port so health probes get an honest diagnosis instead of a dead port.

## Signed origin admission

`recipe/origin_proxy.py` owns the tunnel port and forwards only the exact paid
chat route after `src/szl_inference_gateway/origin_gate.py` authorizes the
`PAYMENT-CONTEXT` header. The raw llama backend binds to loopback `:11435`.
With those bindings in place, run
`python3 recipe/origin_proxy.py --backend-port 11435 --check-paid-config`
to verify the local secret, JWKS pin and verifier without opening a listener.
The boot recipe performs this check before downloads and uses
`--require-paid-config` on each proxy start. Standalone diagnostics can
still serve metadata when local validation fails and report `metadata_only`.
A local check cannot establish agreement with the live Worker or payment
settlement. See [the rollout order](docs/ORIGIN_BODY_SHA256_BINDING.md)
and [the payment gate](docs/PAYMENT_CONTEXT_GATE.md).
### forever-home profile

`--profile forever-home` (or `ORIGIN_PROFILE=forever-home`) serves the shared
`qwen4-35b-a3b-q4-test` server on `127.0.0.1:28300` instead of the recipe
backend. The address is fixed in source; any other port is refused, and the
profile cannot be combined with the Cosmos or Ollama catalog options.
`GET /v1/models` lists that one model with no server details. If the backend
serves anything else, it returns 503 `BACKEND_MODEL_MISMATCH`.

Without valid payment keys the proxy starts as `metadata_only` and refuses
chat. The shared profile accepts one chat request at a time per proxy process.
An overlapping request returns 503 before authorization. Each request may carry
up to 16 KiB of UTF-8 JSON and 1–32 text messages. Supply the exact model ID
and an integer `max_tokens` from 1 through 256. The only optional field is
`stream`, which must be false. Each message contains only `role` and `content`.

After payment authorization the proxy checks the body and backend catalog
before forwarding the original request bytes. A rejected request at that
stage may already have consumed its payment context. A successful response
must name the same model and contain one assistant message with nonblank
text encodable as UTF-8. Blank text and unpaired surrogates return HTTP 502
with `PROFILE_COMPLETION_UNVERIFIED`. Do not automatically retry a paid request
after that response. Valid text retains its original bytes. These controls
limit concurrent work and output per call. They provide no daily quota,
fair scheduling across replicas, model weight attestation or production approval.

## Cloudflare + x402 monetization

The monetization worker is zone-wide: it follows any origin behind the zone automatically, so cutover to this origin was a single DNS record change (CNAME to the tunnel) and **rollback is the same single DNS PATCH back**. Pricing lives in the worker (USDC on Base, $0.02 per request). See the [Cloudflare monetization gateway docs](https://developers.cloudflare.com/monetization-gateway/) and the [x402 specification](https://github.com/x402-foundation/x402).

## Python package

```bash
pip install szl-inference-gateway
python -m szl_inference_gateway --base https://inference.a-11-oy.com
```

**Default is now GET-only.** The CLI reads `/health` and `/v1/models`, never sends an unsigned POST, and returns an honest `HOLD` with `NOT_PROBED_READ_ONLY` even when both GET endpoints return HTTP 200. The x402 posture parser also rejects conflicting duplicate JSON keys in either the canonical `PAYMENT-REQUIRED` header or an explicit JSON challenge body; ambiguous payment terms remain `HOLD`, not a posture match or settlement. A read-only check therefore exits nonzero by design; it is not a payment or generation test.

For an **independently authorized** bounded x402 challenge check only, the operator must explicitly pass *both* `--allow-unsigned-post --acknowledge-inference-risk`. This sends **one** anonymous `POST /v1/chat/completions` with `max_tokens=1` to the exact canonical HTTPS host, without following redirects. **If the paywall and origin authorization are missing, that one request can execute model generation or spend GPU. Do not run it without separate approval.** An unsigned 402 challenge matches only `POSTURE_MATCH_NOT_SETTLEMENT`, never settlement, source integrity, independent JWT validation, model quality, uptime or production admission. The probe itself uses only the Python standard library and cannot validate Cloudflare's origin `PAYMENT-CONTEXT` signature.

## Repository layout

- `recipe/entrypoint.sh` — the v7 container boot recipe (as deployed)
- `recipe/diag.py` — diagnostic fallback server
- `src/szl_inference_gateway/` — posture probe package
- `tests/` — offline tests (pure parsing; no network)
- `.github/workflows/publish-pypi.yml` — canonical SZL PyPI release path (Trusted Publishing via OIDC; no API tokens anywhere)

## Scope & limits

This repository documents the source-owned gateway and separately distinguishes read-only discovery, x402 challenge posture and signed origin authorization. The recipe enforces the origin-side gate before paid forwarding and fails boot when its runtime JWKS configuration is absent. It does not claim model quality, SLA, uptime, or paid-transaction correctness beyond the receipts linked above. The probe reports what it measured, or an error - never a fake ready state.

## License

Apache-2.0 (see [LICENSE](LICENSE)). Third-party components used by deployments of this recipe: llama.cpp (MIT, PrismML-Eng fork build), cloudflared (Cloudflare), and the Ternary-Bonsai-2-27B model weights, which carry their own license on the [Hugging Face Hub](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf).


## Published releases (PyPI alignment)

- `szl-inference-gateway` **0.1.0** on PyPI: <https://pypi.org/project/szl-inference-gateway/>
  - `szl_inference_gateway-0.1.0-py3-none-any.whl` sha256 `4d26f772067f66bf8e273025b65ddeac05ece11fbe7a53a40faebae48e6ea81c`
  - `szl_inference_gateway-0.1.0.tar.gz` sha256 `23ded6fb282326682f2b7edb522aa32887732402f7372c4c07ff60ea15746689`
- The receipt, verdict and lineage schema dataset is identified as `SZLHOLDINGS/szl-evidence-schemas`. Anonymous access was unavailable. See the [evidence-core repository](https://github.com/szl-holdings/szl-evidence-core) for the public implementation.
