# Signed PAYMENT-CONTEXT origin gate

The production recipe now exposes only recipe/origin_proxy.py on the tunnel
port. llama-server binds to loopback port 11435 and cannot receive public
traffic directly. The proxy exposes GET /health and /v1/models for
read-only posture checks. It forwards only POST
/v1/chat/completions requests that pass authorize_payment_context.

The gate requires two runtime settings:

- PAYMENT_CONTEXT_JWKS_FILE points to an operator-injected Ed25519 JWKS
  document.
- PAYMENT_CONTEXT_JWKS_SHA256 is the exact SHA-256 digest of those bytes.

The key document is never fetched by the recipe or committed to source. Every
paid request must carry a signed PAYMENT-CONTEXT JWT with EdDSA, a pinned
kid, the exact resource audience, scheme=exact, amount 20000, and a bounded
iat/nbf/exp window. The process-local replay cache consumes each token once.
Missing, malformed, wrong-route, unknown-key, bad-signature, wrong-audience,
wrong-amount, expired, or replayed requests receive a fixed HOLD response
and never reach llama-server.

The source gate establishes per-request inference admission. Operators still
need deployment-level negative tests and key-custody review before treating
a live endpoint as independently verified.

The [split Ollama text origin](SPLIT_OLLAMA_ORIGIN.md) uses the same protected chat route for eight digest-pinned model IDs across two fixed loopback backends.

## Single-host replay protection

The default cache lasts for one process. For workers on a single Linux host,
provision a fresh SQLite file in a dedicated local directory owned by the
service account with mode 0700. As that account run
`python -m szl_inference_gateway.replay_store --initialize /absolute/private-dir/ledger.sqlite`
once. Set `ORIGIN_REPLAY_DB` or pass `--replay-db` with the same absolute path
to every origin worker. Only a provisioned private file is accepted.
The initializer refuses to overwrite an existing ledger.

A successful commit reserves the verified token digest for the full maximum
token lifetime. Lock timeout, storage failure, clock regression and capacity
exhaustion deny forwarding. The ledger holds digests and times only. It is
independent of payment settlement. A worker crash after commit can consume a
token even when forwarding did not finish.

Use one trusted persistent local filesystem. Multiple machines, copied
ledgers, stale backups and network filesystems are outside this guarantee.
Keep the database and SQLite sidecar files together. Drain paid traffic and
wait out the full validity window before switching stores, restoring a
backup or reverting to the original single-process configuration. Verify
duplicate rejection across worker restarts before admitting paid traffic.
