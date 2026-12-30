"""Private Ray Serve receiver for the authenticated origin. No public listener."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import stat
import time

from .cosmos_profile import (
    COSMOS_MODEL_ID, COSMOS_MODEL_SHA, current_lease_id, current_reservation_id,
    evaluate_cosmos_readiness,
)
from .cosmos_wire import _object, parse_request, checked_response

LEASE = Path("/run/szl/cosmos/lease.json")


def read_lease() -> dict:
    # Only the trusted scheduler can write this root-owned mount. No HTTP lease input.
    fd = os.open(LEASE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise PermissionError("untrusted lease")
        # Check this open file, even when the scheduler renews by replacement.
        try:
            readonly = os.fstatvfs(stream.fileno()).f_flag & os.ST_RDONLY
        except (AttributeError, NotImplementedError, OSError) as exc:
            raise PermissionError("lease mount unverified") from exc
        if not readonly:
            raise PermissionError("writable lease mount")
        data = stream.read(8193)
        if len(data) > 8192:
            raise ValueError("oversize lease")
        return _object(data)


def admit(lease, uuid, now):
    lease_id = current_lease_id(lease, uuid, now)
    if lease_id is None:
        raise ValueError("invalid lease")
    return lease_id


def decode_image(raw):
    from PIL import Image

    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as image:
        if max(image.size) > 4096 or image.width * image.height > 4_194_304:
            raise ValueError("image dimensions")
        # A one-frame APNG reports n_frames == 1 and is_animated == False.
        if (getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) != 1
                or image.get_format_mimetype() == "image/apng"):
            raise ValueError("expected a still image")
        image.verify()
    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG")) as image:
        return image.convert("RGB")


# SHA-256 of the canonical filename -> SHA-256 map for the runtime snapshot.
# Exclude only repository documentation. Additional model inputs must fail closed.
SNAPSHOT_DIGEST = "6d283493c55895a9107e681bad50d691861edb885388f6e04fb3e4fe5a911ff3"


def _inventory(root):
    if root.name != COSMOS_MODEL_SHA or root.is_symlink():
        raise RuntimeError("unexpected snapshot")
    files = {}
    for path in root.iterdir():
        if path.name in {".gitattributes", "README.md"}:
            continue
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError("invalid snapshot entry")
        files[path.name] = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
    return files


def verify_snapshot(root):
    """Hash once before loading. Detect file changes during hashing and use."""
    files = _inventory(root)
    hashes = {}
    for name in files:
        with (root / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    raw = json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT_DIGEST or _inventory(root) != files:
        raise RuntimeError("snapshot mismatch")
    return files


def _require_readonly(root, files):
    """Check the replica's mount view, including bind mounts and Hub blob targets."""
    try:
        # statvfs follows symlinks. A snapshot-only bind may leave blobs writable.
        for path in (root, *(root / name for name in files)):
            if not (os.statvfs(path).f_flag & os.ST_RDONLY):
                raise RuntimeError("writable snapshot mount")
    except (AttributeError, NotImplementedError, OSError):
        raise RuntimeError("snapshot mount unavailable") from None


def _check_inputs(root, files):
    if _inventory(root) != files:
        raise RuntimeError("runtime snapshot changed")
    _require_readonly(root, files)


def _runtime_revision(root, files, model, processor):
    # Newer Transformers no longer retains _commit_hash on the model config.
    # Require the verified local inputs and both loader identities in all versions.
    _check_inputs(root, files)
    if (model.config.name_or_path != str(root)
            or processor.tokenizer.name_or_path != str(root)):
        raise RuntimeError("runtime snapshot changed")
    declared = getattr(model.config, "_commit_hash", None)
    if declared is not None and declared != root.name:
        raise RuntimeError("runtime revision changed")
    return root.name


class LeaseChanged(RuntimeError):
    """Scheduler reassignment during discovery."""


def _observed_uuid():
    try:
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("one isolated GPU required")
        device = torch.cuda.get_device_properties(0)
        if "Blackwell" not in device.name:
            raise RuntimeError("Blackwell required")
        if device.uuid is None:
            raise RuntimeError("missing device UUID")
        uuid = str(device.uuid)
        return uuid if uuid.startswith("GPU-") else "GPU-" + uuid
    except Exception:
        raise RuntimeError("device unavailable") from None


def startup_device():
    """Only discover hardware for a live reservation. Bind both reads to the device."""
    record = read_lease()
    reservation = current_reservation_id(record, time.time())
    if reservation is None:
        raise ValueError("invalid lease")
    uuid = _observed_uuid()
    admit(record, uuid, time.time())
    if admit(read_lease(), uuid, time.time()) != reservation:
        raise LeaseChanged("lease changed")
    return uuid, reservation


def main():
    """Private scheduler preflight. Do not load weights or grant serving authority."""
    try:
        startup_device()
    except FileNotFoundError:
        result = "LEASE_MISSING"
    except PermissionError:
        result = "LEASE_UNTRUSTED"
    except OSError:
        result = "LEASE_UNAVAILABLE"
    except ValueError:
        result = "LEASE_INVALID"
    except LeaseChanged:
        result = "LEASE_CHANGED"
    except RuntimeError:
        result = "DEVICE_UNAVAILABLE"
    else:
        result = "LEASE_AND_DEVICE_MATCH"
    print(json.dumps({"schema": "szl.cosmos.device-check/v1", "result": result,
                      "serving_verified": False, "execution_authority": False}))
    return 0 if result == "LEASE_AND_DEVICE_MATCH" else 1


class CosmosWorker:
    def __init__(self):
        self.uuid, self.lease_id = startup_device()
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self._check_lease()
        self.root = Path(snapshot_download(
            COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA, local_files_only=True,
        ))
        _require_readonly(self.root, _inventory(self.root))
        self.files = verify_snapshot(self.root)
        self._check_lease()
        _check_inputs(self.root, self.files)
        options = dict(local_files_only=True, trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(str(self.root), **options)
        self._check_lease()
        _check_inputs(self.root, self.files)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            str(self.root), **options, use_safetensors=True, dtype=torch.bfloat16,
            # Keep the verified snapshot self-contained even when Hub kernels are installed.
            use_kernels=False, device_map={"": 0},
        ).eval()
        self._check()

    def _check_lease(self):
        lease = read_lease()
        if admit(lease, self.uuid, time.time()) != self.lease_id:
            raise RuntimeError("lease changed")
        return lease

    def _check(self):
        lease = self._check_lease()
        revision = _runtime_revision(self.root, self.files, self.model, self.processor)
        health = self.model.device.type == "cuda" and not self.model.training
        profile = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID], backend_healthy=health, lease_receipt=lease,
            observed_gpu_uuid=self.uuid,
            served_model_revisions={COSMOS_MODEL_ID: revision},
        )
        if profile["state"] != "READY":
            raise RuntimeError("profile unavailable")

    def generate(self, image, prompt, limit):
        import torch

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt},
        ]}]
        formatted = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        inputs = self.processor(text=[formatted], images=[image], return_tensors="pt").to("cuda:0")
        self._check()
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        tokens = output[:, inputs["input_ids"].shape[1]:]
        if not 1 <= tokens.shape[1] <= limit:
            raise ValueError("unexpected output length")
        return self.processor.batch_decode(tokens, skip_special_tokens=True)[0]

    def handle(self, raw):
        import json

        self._check()
        image, prompt, limit = parse_request(raw)
        answer = self.generate(decode_image(image), prompt, limit)
        self._check()
        return checked_response(json.dumps(dict(
            model=COSMOS_MODEL_ID, revision=COSMOS_MODEL_SHA, answer=answer, fallback=False,
        )).encode())

    async def __call__(self, request):
        from starlette.responses import Response

        if request.method != "POST" or request.url.path != "/generate" or request.url.query:
            return Response(status_code=404)
        if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
            return Response(status_code=415)
        try:
            raw = bytearray()
            async for chunk in request.stream():
                if len(raw) + len(chunk) > 1_048_576:
                    return Response(status_code=413)
                raw.extend(chunk)
            payload = self.handle(bytes(raw))
            return Response(payload, media_type="application/json", headers={"Cache-Control": "no-store"})
        except Exception:
            # Never echo a prompt, image, traceback, lease, or model exception.
            return Response(status_code=503)


def application(args):
    """Ray Serve application builder. The operator owns the isolated loopback proxy."""
    from ray import serve

    if args:
        raise ValueError("runtime overrides unsupported")
    return serve.deployment(
        num_replicas=1, max_ongoing_requests=1, max_queued_requests=1,
        ray_actor_options={"num_gpus": 1},
    )(CosmosWorker).bind()


if __name__ == "__main__":
    raise SystemExit(main())
