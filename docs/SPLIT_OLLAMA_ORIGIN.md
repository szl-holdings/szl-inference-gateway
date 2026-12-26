# Split Ollama text origin

The optional profile uses the existing paid chat endpoint and the existing
Cloudflare PAYMENT-CONTEXT verification, audience, amount and replay checks.
The local-only policy admits six exact model IDs. The existing mixed
policy additionally admits two cloud tags.

| Backend socket in the origin's private network namespace | Exact model IDs |
| --- | --- |
| `127.0.0.1:11435` | `qwen2.5-coder:32b`, `qwen3:4b-instruct`, `ministral-3:3b`, `Qwen/Qwen2.5-Coder-1.5B-Instruct:latest`, `qwen2.5-coder:1.5b`, `llama3.1:8b` |
| `127.0.0.1:11436` | `kimi-k3.1-pro:cloud`, `nemotron-3.5-super:cloud` |

Set `ORIGIN_OLLAMA_CATALOG_FILE` or pass `--ollama-catalog` to
`recipe/origin_proxy.py`. Select `--ollama-profile blackwell-local-only`
(or `ORIGIN_OLLAMA_PROFILE=blackwell-local-only`) explicitly for the local
policy; its pin file must contain **exactly the six local IDs**. It makes
zero catalog calls to the cloud daemon and refuses cloud chat IDs. This
profile name describes intended placement, not measured physical host,
GPU, exclusive lease, or inference authorization.

The mixed eight-ID policy is `--ollama-profile mixed`. For compatibility,
an existing catalog file without a profile option still selects mixed;
a six-key file is rejected unless the local-only profile was explicitly
selected. Supply a UTF-8 JSON object mapping each exact ID for the selected
profile to its separately approved, nonzero Ollama manifest SHA-256
(64 lowercase hexadecimal characters). It accepts no extra IDs or
destinations. The process reads the file at startup. A profile option
without a pin file is invalid. Mount the file read-only and provision private
loopback backends outside this proxy. No catalog file and no profile option
continues to use the existing single llama.cpp backend; the forever-home
boot recipe remains unchanged.

`GET /v1/models` returns all exact IDs of the selected profile with their
modification timestamps and manifest digests only when every required tag
matches. `GET /health` retains its previous status semantics: the catalog
must pass on success. `GET /readyz` is a new **catalog-metadata-only**
readiness result with the selected profile and `execution_qualified: false`;
`GET /livez` is process-only and performs no daemon lookup. These two routes
are available in catalog mode. Missing, ambiguous, mismatched, unavailable,
busy, or late catalogs return 503, never a partial or stale success.

Both mixed catalog reads run concurrently within one four-second absolute
monotonic deadline (including connect, send, response headers/body and
validation). This leaves margin below the edge's five-second metadata
deadline. Each socket receive is re-armed against the remaining total time,
not a fresh inactivity timeout. The body is bounded to 1 MiB; at most four
catalog operations per origin process can be active (two joined readers per
mixed scan). A saturated slot refuses immediately rather than queueing;
no retry or cross-venue fallback. CPU/OS scheduling is not a real-time
guarantee, so a result finishing after the deadline is refused rather than
advertised as fresh.

Chat requires an admitted signed context first, then verifies the selected model
on its assigned backend immediately before forwarding the original request.
The proxy makes one forward to that backend without model fallback. It does
not expose either backend's management API or forward payment credentials.

A manifest check observes the daemon at the time of inspection. Local tags
must have no remote provider metadata. Each cloud tag must name
`https://ollama.com` and its matching remote model. Ollama can return that model
without the `:cloud` tag on a completion. The proxy preserves the upstream
response label. A cloud tag identifies a provider manifest; a loopback cloud
daemon can execute remotely. Establish physical host/lease, executing-weight identity, approved
provider account and payment settlement independently. Catalog metadata alone
is not operational or production admission. A private test signer can qualify
software behavior only. Use the [payment gate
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
