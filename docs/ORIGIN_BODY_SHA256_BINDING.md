# Origin gate: guard-signed body_sha256 binding (P5 direct-origin bypass)

Status: source change on a feature branch. Not deployed. No secret is stored in this repository.

## What changed

Paid POST admission in `origin_gate.py` now requires, in addition to the signed
Cloudflare `PAYMENT-CONTEXT` (POST method, path audience, time claims, token
SHA-256 replay), a guard-signed origin binding produced by the Cloudflare Worker
`szl-inference-guard`:

| Header | Value |
|---|---|
| `X-SZL-Origin-Gate` | `v1` |
| `X-SZL-Origin-Body-Sha256` | lowercase hex SHA-256 of the exact raw request body (empty body: `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`) |
| `X-SZL-Origin-Timestamp` | unix seconds at signing |
| `X-SZL-Origin-Signature` | lowercase hex HMAC-SHA256 under `ORIGIN_GATE_HMAC_SECRET` |

Canonical signing input (LF-separated ASCII, no trailing LF):

```text
szl-origin-gate-v1
POST
<path>
<body_sha256>
<timestamp>
<sha256 hex of the PAYMENT-CONTEXT token>
```

## Enforcement

- `recipe/origin_proxy.py` passes the exact raw body bytes it read (after the
  existing length and truncation checks) to `authorize_payment_context`.
- `Transfer-Encoding` on a paid POST is rejected with 400 `REQUEST_BODY_AMBIGUOUS`;
  duplicate or comma-joined `Content-Length` is rejected with 400 `REQUEST_LENGTH_INVALID`.
- The binding is verified after PAYMENT-CONTEXT verification and before the replay
  token is consumed, so a tampered body does not burn a legitimate token, and
  before any backend dial.
- Comparisons of the HMAC and of the body digest use `hmac.compare_digest`.
- Denial reasons: `ORIGIN_GATE_KEY_UNAVAILABLE`, `ORIGIN_BODY_UNAVAILABLE`,
  `ORIGIN_BODY_SHA256_MISSING`, `ORIGIN_BODY_SHA256_MALFORMED`,
  `ORIGIN_BODY_SHA256_MISMATCH`, `ORIGIN_GATE_HEADER_DUPLICATE`,
  `ORIGIN_GATE_HEADER_MALFORMED`, `ORIGIN_GATE_VERSION_UNSUPPORTED`,
  `ORIGIN_GATE_SIGNATURE_MALFORMED`, `ORIGIN_GATE_SIGNATURE_INVALID`,
  `ORIGIN_GATE_TIMESTAMP_INVALID`. Timestamp skew limit is 60 seconds.
- Legacy requests carrying only `PAYMENT-CONTEXT` are rejected (no compatibility bypass).
- GET handling is unchanged.

## Configuration and rollout order

The origin reads `ORIGIN_GATE_HMAC_SECRET` (at least 32 bytes). If it is absent,
every paid POST is denied with `ORIGIN_GATE_KEY_UNAVAILABLE`.

Because this gate rejects unsigned paid POSTs, deploy order matters:

1. Configure the same `ORIGIN_GATE_HMAC_SECRET` as a Worker secret on
   `szl-inference-guard` and deploy the guard change that signs the binding.
2. Configure `ORIGIN_GATE_HMAC_SECRET` on the origin and deploy this gate.

Reversing that order denies all paid POSTs at the origin. Both steps need
Stephen's named approval. Rollback is reverting this change; it does not weaken
the existing PAYMENT-CONTEXT checks.
