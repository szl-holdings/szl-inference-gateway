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

## Offline mixed-profile checks

Run `python -m szl_inference_gateway.mixed_evidence` in an installed checkout.
None of the commands connect to an origin or authorize a payment. Use a new
private directory per observation. Keep the independently approved pins,
the original plan and the client's records under operator control.

### Compare public client compatibility first

Save the public OpenAI model-list JSON as `public.json`. Run this command
before considering any traffic change.

```sh
python -m szl_inference_gateway.mixed_evidence compare --catalog public.json
```

The comparison uses exact IDs. It reports how many IDs a replacement would
retire and which required IDs are missing. A nonzero retirement count needs
a client migration or continued service for those IDs. It is unsafe to
replace an unrelated model behind an existing name. Exit 0 here only means
the two sets of names match. Digests and execution are checked separately.

### Check responses from an approved independent client

1. Capture a fresh successful `GET /v1/models` body from the private mixed
   candidate in `before.json`. With the approved eight-key pin file, issue
   one plan immediately before the test. Use an unused path and retain the
   unmodified output separately from the client's evidence.
2. Each entry in `plan.json` under `challenges` maps one exact request model
   to the expected text. The authorized client must make an independent,
   non-streaming chat request for each exact model, asking it to return only
   that text. Do not route to a fallback. Keep only the HTTP status and
   original parsed JSON body per model in the private `replies.json` object.
   The format is `{"<exact model ID>":{"status":200,"body":{...}}, ...}`.
   Preserve response fields and reject duplicate JSON keys at capture.
   Never include request headers or credentials. This step requires its own
   authorization. Issuing a plan cannot spend funds.
3. Capture a second successful list from the same origin as `after.json`
   after all responses. Check within 30 minutes of issue.

```sh
umask 077
python -m szl_inference_gateway.mixed_evidence issue --pins pins.json --before before.json > plan.json
# Only proceed after exit 0 and independent capture of the eight replies and final list.
python -m szl_inference_gateway.mixed_evidence check --pins pins.json --plan plan.json --after after.json --replies replies.json
```

Exit 2 means a mismatch or unusable input. Exit 0 on `check` requires stable
digests and creation times, eight unique challenges, eight HTTP 200 responses,
and one completed assistant choice with the exact content per model. Only
the two cloud reply labels can drop `:cloud`. An exact echo can fail for a
healthy model. Preserve failures for review and never edit the response.

The files are unsigned. Consistency cannot establish capture provenance,
provider identity, hardware placement, source revision, settlement, or
production authorization. The same plan can be checked again within the
window. A fresh run needs a fresh plan. Independently retain the protected
client's request and settlement receipts and verify the deployment before
cutover. Neither a consistent synthetic fixture nor a private provider call
establishes paid-route operation.
