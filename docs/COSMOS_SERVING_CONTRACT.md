# Cosmos3 Nano serving contract

The origin proxy exposes `POST /v1/cosmos/generate` only when the request has the same signed `PAYMENT-CONTEXT`, pinned JWKS, exact audience, amount, timing, and replay checks used by the existing paid route.

The request is forwarded to a separately pinned loopback Ray Serve port from `COSMOS_BACKEND_PORT`. The backend contract is the Cosmos framework Ray Serve API at `/generate`. The port is optional for existing text deployments and a missing port returns `503 COSMOS_BACKEND_UNCONFIGURED`.

The served model must be `SZLHOLDINGS/cosmos3-nano-vlm-forge-run2@63ca28e1c5a82a14a0213d650ae723039e435eab`. A model listing, Space HTTP status, or shared GPU free memory does not qualify the service. A dedicated lease receipt and an authenticated bounded generation receipt are required before production promotion.

Run `recipe/origin_proxy.py --check-paid-config` with the same backend, listener,
catalog and Cosmos settings used at launch. This local check validates the
configured port layout and payment keys without opening a listener. The
optional Cosmos port must be in 1024–65535 and distinct from the listener
and text backend. An Ollama catalog also reserves ports 11435 and 11436.
An explicit listener or Cosmos port takes precedence over its environment
default. This check cannot verify port availability, lease ownership or
successful inference.

## Overload and retries

Use a single origin process for the single private replica. After a bounded
body read, at most one Cosmos POST per process can proceed to authorization
and forwarding. An overlapping request receives HTTP 503 with reason
`COSMOS_ORIGIN_BUSY` and `Retry-After: 1` before that attempt checks or
consumes a payment context. Busy is independent of credential validity.
No automatic retry or settlement occurs here. A later request must still
pass every payment, binding, freshness and replay check. Text and health
requests use separate capacity.

Ray Serve also limits each router to one queued request and one ongoing
request per replica. Use a Ray Serve version that supports
[`max_queued_requests`](https://docs.ray.io/en/latest/serve/production-guide/best-practices.html).
These limits are per process and per caller. They do not cancel a GPU
operation on disconnect, reserve a device, or guarantee response time.
Do not replay an ambiguous timeout or downstream failure.

## Bounded generation

After payment authorization the origin requires application/json containing only
`image_b64` (canonical base64 PNG or JPEG up to 640 KiB decoded), a trimmed
nonempty `prompt` of at most 1024 characters and an integer `max_new_tokens`
from 1 through 48. The worker must decode the image under a pixel limit and
enforce the requested generation budget. The origin checks the file signature
and size before forwarding. The request contains no remote media reference.

The loopback backend returns HTTP 200 application/json with only `model`,
`revision`, `answer`, and `fallback`. The first two must match the immutable
profile and the answer must be nonempty and at most 4096 characters.
Only the JSON boolean false is accepted for fallback. Rejected responses do
not relay upstream content. A payment context is consumed before input
validation, so invalid input after authorization consumes the context.
The integration test uses an ephemeral issuer and an isolated loopback fixture.
No test provides deployment, real generation or lease evidence.

## Private receiver

The Ray Serve builder is `szl_inference_gateway.cosmos_worker:application`.
Use the reviewed private environment with Ray Serve, Starlette, Pillow,
PyTorch, Accelerate and Transformers supporting Qwen3-VL. Keep the Ray HTTP
proxy on 127.0.0.1, route prefix /, in the same isolated network namespace
as the signed origin. Point COSMOS_BACKEND_PORT at that private listener.
Never publish the receiver or Ray dashboard. Without isolation the receiver
must stay stopped because only the origin verifies payment.

Prestage the exact model and processor in the trusted Hub cache. Loading is
offline, without remote code. The model loader sets `use_kernels=False` so that
Transformers uses its built-in implementations. A local model snapshot alone
does not supply optional Hub kernels such as `kernels-community/rotary`.
Check a cold model load and bounded generation with network access disabled.
A direct hardware check cannot qualify a serving worker or replace the
lease and authenticated origin checks. Only one GPU is visible in this replica.

Mount the verified model cache read-only inside the isolated worker. Include
the revision directory and its sibling blob store at their original relative
paths. A read-only snapshot directory alone can still reference writable
blobs. File permissions alone are insufficient. Keep the backing storage
under operator control and prevent writes from other processes.

The worker checks the Linux read-only mount flag on the directory and every
runtime file, following symlinks. It checks before hashing, before each
loader, and alongside the runtime identity checks around generation. A
writable or unreadable mount stops admission. A standalone `verify_snapshot`
only validates staged bytes and metadata. The worker also checks the
snapshot directory name and the SHA-256 manifest before loading. It loads
both the processor and model from that directory and rechecks their paths
and file metadata around generation. A conflicting revision is rejected
even when the files match. The cache must remain under operator control.

To reproduce the digest from an independently verified copy of the pinned
snapshot, hash every top-level runtime file with SHA-256. Omit only
`.gitattributes` and `README.md`. Encode the filename to lowercase hex digest
mapping as UTF-8 JSON using sorted keys, ASCII escaping and no whitespace
or trailing newline. SHA-256 of those bytes must equal `SNAPSHOT_DIGEST`.
Never refresh this value from an unverified serving cache.
The scheduler supplies a root-owned read-only /run/szl/cosmos/lease.json in a
trusted directory. On every open the receiver checks the read-only mount flag
through the file descriptor before parsing. A 0444 file on a writable mount
or an unavailable mount check yields LEASE_UNTRUSTED. The five profile fields are supplemented with a lease_id
and integer issued_at and expires_at UTC seconds. Renew within 300 seconds
using the same lease ID. Changing the reservation requires a new replica.
The scheduler must isolate and reclaim the GPU on lease loss. The receiver
checks admission before model loading, before and after generation and
rejects substitutions, animation and oversized decoded images.
A missing lease or runtime is a deployment hold. Offline contract tests do
not authorize traffic. Real GPU inference and an authenticated generation
receipt remain required.

## Private device preflight

Inside the assigned replica, run `python -m szl_inference_gateway.cosmos_worker`
before starting Ray Serve. The command reads the fixed scheduler mount, checks
the reservation and discovers the single visible Blackwell device only if
the first record is usable. It compares the device UUID with both scheduler
reads. Renewal may extend the same reservation while its original record
remains current. An expired record, reassignment or missing runtime stops
startup. The receiver repeats the check independently.

Exit 0 means `LEASE_AND_DEVICE_MATCH` at the time of the check. Exit 1
indicates a hold. The JSON contains neither identifier. The command does
not load weights, start a listener, issue a lease or verify real generation.
Keep the serving and payment checks above in place.
