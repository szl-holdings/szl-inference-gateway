# Split Ollama text origin

The optional profile uses the existing paid chat endpoint and the existing
Cloudflare PAYMENT-CONTEXT verification, audience, amount and replay checks.
Its local socket serves six exact model IDs. Its cloud socket serves two.

| Backend socket in the origin's private network namespace | Exact model IDs |
| --- | --- |
| `127.0.0.1:11435` | `qwen2.5-coder:32b`, `qwen3:4b-instruct`, `ministral-3:3b`, `Qwen/Qwen2.5-Coder-1.5B-Instruct:latest`, `qwen2.5-coder:1.5b`, `llama3.1:8b` |
| `127.0.0.1:11436` | `kimi-k3.1-pro:cloud`, `nemotron-3.5-super:cloud` |

Set `ORIGIN_OLLAMA_CATALOG_FILE` or pass `--ollama-catalog` to
`recipe/origin_proxy.py`. Supply a UTF-8 JSON object mapping **each exact ID**
to its separately approved Ollama manifest SHA-256 (64 lowercase hexadecimal
characters). It accepts no additional IDs or destinations. The process reads
the file at startup. Mount it read-only. Keep both backend bindings private,
restrict backend model management to the owner, and provision each relay
outside this proxy. The default launch without a catalog uses the existing
single llama.cpp backend. The Salad boot recipe starts that legacy backend.

The existing `GET /v1/models` returns all eight exact IDs, their modification
timestamps as OpenAI `created` values, and their manifest digests only when both Ollama `/api/tags` catalogs match their assigned pins.
The existing `GET /health` checks the same contract. Either returns 503 for
missing, ambiguous or mismatched entries or an unreachable catalog. Chat
requires an admitted signed context first, then verifies the selected model
on its assigned backend immediately before forwarding the original request.
The proxy makes one forward to that backend without model fallback. It does
not expose either backend's management API or forward payment credentials.

A manifest check observes the daemon at the time of inspection. Local tags must have no remote provider metadata. Each cloud tag must name
`https://ollama.com` and its matching remote model. Ollama can return that model
without the `:cloud` tag on a completion. The proxy preserves the upstream
response label. A cloud tag identifies a provider manifest. Establish executing-weight identity, provider
account admission and payment settlement independently if required. A private
test signer can qualify software behavior only. Use the [payment gate
procedure](PAYMENT_CONTEXT_GATE.md) for the operator-controlled production
JWKS file and independently approved pin.

## Nemotron 3.5 cutover

The earlier eight-model staging check used the catalog in `77c4895`, including
`nemotron-3-ultra:cloud`. It does not qualify the replacement. Before
switching profiles, verify that the private cloud daemon lists exactly one
`nemotron-3.5-super:cloud` entry in `/api/tags`, with remote model
`nemotron-3.5-super`, provider `https://ollama.com`, and the independently
approved manifest digest. A successful direct chat or `/api/show` response
alone cannot establish that pin.

Replace the retired entry in the eight-key pin file using the newly approved
digest. Restart the proxy in staging, check `/health` and `/v1/models`, and
repeat the signed chat test for the new ID before deployment. The old pin
file fails startup. An absent or mismatched tag blocks catalog readiness
and requests for that model. The proxy never substitutes Ultra.
