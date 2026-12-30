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
continues to use the existing single llama.cpp backend; the legacy recipe runs only in single-backend mode. It refuses either catalog environment variable before starting setup.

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

### Preserve existing clients when adding one Unity cloud route

For an existing Unity catalog, use the offline comparison below before a
candidate can replace any live route. Save the original and proposed OpenAI
model lists independently. This narrow check accepts the Unity list format
with id, object, owned_by and optional engine. Unity 1.7 Blackwell entries
owned by `szl-blackwell-gpu` with an engine may also declare `route` and
`noca_upstream_model` together. Compare captures from the same routing
baseline. Changing, adding or removing either field on a preserved entry
blocks the comparison. It also rejects duplicate IDs, unknown fields, changes
to owner or engine, missing models and unplanned additions. Kimi Pro and Nemotron 3.5 Super must have
their exact cloud IDs and cloud ownership. A local Nano alias cannot stand in
for Super.

```sh
python -m szl_inference_gateway.unity_compat --before original.json --candidate proposed.json
```

Catalog-only comparison always exits 2. For a separately authorized client
test, select the exact Super ID and ask for a unique single-use ASCII string
of 16 to 256 characters without spaces. Save that expected JSON string
independently as challenge.json. Save the original parsed response as
`{"status":200,"body":{...}}` in reply.json. Omit all headers and credentials.
The command never sends a request or makes a payment.

```sh
python -m szl_inference_gateway.unity_compat --before original.json --candidate proposed.json \
  --reply reply.json --challenge challenge.json
```

Only a compatible catalog and a consistent completed reply can exit 0.
The check also compares the engine reported in the Unity response with
the requested Super route. This is a consistency check of operator inputs.
It cannot authenticate the origin, verify the weights, establish payment,
prove GPU placement or authorize publication. Keep the signed origin checks
and release gates in place.

### Validate a Unity streaming capture

For an independently authorized streaming test, use a fresh challenge. Store
the HTTP status as `status`, the Content-Type value as `content_type`, and
the unmodified SSE text as `body` in a JSON object. Omit all other headers.
The complete file is limited to 256 KiB. Run the following offline check.

```sh
python -m szl_inference_gateway.unity_compat --before original.json --candidate proposed.json \
  --stream stream.json --challenge challenge.json
```

This strict check expects Unity's single-line data events in order. It
requires an assistant role, exact challenge text, one stop, consistent usage
counts and the terminal `[DONE]` record. Each event must identify the same
request and Super engine, including the usage event. An engine missing from
the deployed stream yields a mismatch even if the text is correct. A
successful result covers only this captured mode. Check the regular reply
separately. Never retry a billed request to obtain missing evidence.

### Verify Kimi and Super together

Use two independently authorized Unity chat captures from the same candidate.
Each may be a regular reply or an SSE stream in the formats above. Save the
two envelopes in one object keyed by `kimi-k3.1-pro:cloud` and
`nemotron-3.5-super:cloud`. In a separate file, map exactly those keys to
different fresh challenge strings generated before the requests. Do not
derive the challenges from the responses. Each file is limited to 256 KiB.

```sh
python -m szl_inference_gateway.unity_compat --before original.json --candidate proposed.json \
  --pair captures.json --challenge challenges.json
```

The pair requires two distinct completion IDs, exact model and engine
identity, and completed replies to the corresponding challenges. A fallback,
a partial stream or one successful route alone fails. The single-route modes
still check Super only. The CLI reports aggregate consistency without printing
IDs or challenges. It keeps no replay ledger. Enforce challenge freshness
across batches at capture time. Raw Ollama replies lack Unity metadata and
cannot substitute for these captures. This check grants no execution,
payment, placement or release authority.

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

## Private gateway image

Build from the clean, reviewed repository root on a cloud builder. Use a
Linux host with Docker BuildKit. The split Dockerfile has its own build
context allowlist. Never put private inputs in the build tree.

```sh
docker build -f recipe/Dockerfile.split --label "org.opencontainers.image.revision=$(git rev-parse HEAD)" -t split-gateway:check .
```

The image runs as 10001:10001 with the same command as the Pod. It uses a
digest-pinned Python 3.13 runtime and installs only the CPython origin-shadow
wheel closure with hashes from uv.lock. Changes to that closure require
review of recipe/image_requirements.py. The application modules are copied
into the isolated environment's site-packages. The Bonsai shell recipe is
only read to check its port declaration.

Hosted CI builds without pushing. It runs the isolated readiness command
with a read-only filesystem and disabled network and checks that startup
refuses absent pins. An image ID in a build log is local to that builder.
The release controller must publish and attest the approved artifact,
then supply its registry manifest digest and signed provenance for admission.

## Private split deployment

The single-backend recipe starts Bonsai on 11435. Do not run it in an
Ollama deployment. The private Pod below gives the six local models and
two cloud tags their own Ollama daemons, sharing only the Pod network.
The host listeners remain untouched. The paid gate listens on 127.0.0.1
port 11434 inside the Pod. There is no host port, Service, tunnel or public
route. Render on the release control plane with an installed checkout.

```sh
python3 -m szl_inference_gateway.split_pod render \
  --ollama-image "$APPROVED_OLLAMA_IMAGE" \
  --gateway-image "$APPROVED_GATEWAY_IMAGE" > mixed-origin.json
```

Use immutable repository/image@sha256 references for both images. A digest
alone cannot establish approval. Validate image provenance and use an Ollama
release supporting [local-only mode](https://docs.ollama.com/faq). The
gateway image needs the current package installed with origin-shadow
dependencies, Python 3.12 or newer and the recipe under its working directory.
It must include the recipe directory, including entrypoint.sh for the origin
port check. All containers run as UID and GID 10001. Run the following only
against the selected private release namespace with capacity assigned.

```sh
kubectl --context "$RELEASE_CONTEXT" --namespace "$STAGING_NAMESPACE" create \
  --dry-run=server -f mixed-origin.json
```

### Required inputs

- Reserve one NVIDIA GPU on the approved node pool. Ensure the provider
  supports the [shared Pod network](https://kubernetes.io/docs/concepts/workloads/pods/)
  and GPU resource limits. No model loads or downloads are performed by the
  renderer. It does not reserve a GPU.
- Provision separate private claims named local-ollama and cloud-ollama.
  Each mounts at /home/ollama/.ollama. The first holds all six approved
  local manifests and blobs. The second holds the two cloud tags and the
  service identity approved for that provider. Both must be usable by the
  non-root account. The first daemon disables cloud operation. Keep the
  second daemon isolated from the local weights.
- Use the ConfigMap approved-eight with catalog.json from an independent
  manifest approval. Supply secret paid-jwks with keys.json, and secret
  paid-origin with PAYMENT_CONTEXT_JWKS_SHA256 and ORIGIN_GATE_HMAC_SECRET.
  Provision these through the release environment. Only the gateway receives
  those references. Keep private inputs out of rendered files.
- Provision an exclusive origin-replay claim. Its root must be private
  (0700, owner UID 10001). Initialize a new ledger once using
  `python3 -m szl_inference_gateway.replay_store --initialize /ledger/paid.sqlite`
  as that user with the claim mounted. Preserve the ledger on restarts.
  Use one gate and one writer. SQLite cannot coordinate independent copies.

After the release owner admits the inputs and the server dry run succeeds,
create the named private Pod through the deployment controller. The strict
launcher checks the payment material and both pinned catalogs before binding.
A slow daemon may cause a gateway restart during initial provisioning. The
exec readiness probe checks the loopback catalog every ten seconds, rejects
a missing or changed backend and never qualifies execution or payment.
Investigate any persistent restart. Never resolve it by disabling admission.

Use the independent client and the offline checks above against this private
candidate before attaching an ingress. A passing readiness probe alone
cannot authorize public traffic. Keep the original route and replay history
available until client migration and the Hatun handoff are independently
confirmed.
