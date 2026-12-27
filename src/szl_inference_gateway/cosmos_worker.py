"""Private Ray Serve receiver for the authenticated origin. No public listener."""
from __future__ import annotations

import io
import os
from pathlib import Path
import stat
import time

from .cosmos_profile import COSMOS_MODEL_ID, COSMOS_MODEL_SHA, evaluate_cosmos_readiness
from .cosmos_wire import _object, parse_request, checked_response

LEASE = Path("/run/szl/cosmos/lease.json")


def read_lease() -> dict:
    # Only the trusted scheduler can write this root-owned mount. No HTTP lease input.
    fd = os.open(LEASE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
            raise PermissionError("untrusted lease")
        data = stream.read(8193)
        if len(data) > 8192:
            raise ValueError("oversize lease")
        return _object(data)


def admit(lease, uuid, now):
    if type(lease) is not dict or not isinstance(uuid, str) or not uuid.startswith("GPU-"):
        raise ValueError("missing lease or device")
    start, end = lease.get("issued_at"), lease.get("expires_at")
    lease_id = lease.get("lease_id")
    if (not isinstance(lease_id, str) or not lease_id.strip()
            or type(start) is not int or type(end) is not int
            or not start <= now < end or end - start > 300
            or lease.get("gpu_uuid") != uuid or lease.get("state") != "LEASED"
            or lease.get("owner") != "cosmos" or lease.get("dedicated") is not True
            or lease.get("busy") is not False):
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


class CosmosWorker:
    def __init__(self):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        if torch.cuda.device_count() != 1:
            raise RuntimeError("one isolated GPU required")
        device = torch.cuda.get_device_properties(0)
        if "Blackwell" not in device.name:
            raise RuntimeError("Blackwell required")
        uuid = str(device.uuid)
        self.uuid = uuid if uuid.startswith("GPU-") else "GPU-" + uuid
        self.lease_id = admit(read_lease(), self.uuid, time.time())
        options = dict(revision=COSMOS_MODEL_SHA, local_files_only=True, trust_remote_code=False)
        self.processor = AutoProcessor.from_pretrained(COSMOS_MODEL_ID, **options)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            COSMOS_MODEL_ID, **options, use_safetensors=True, dtype=torch.bfloat16,
            device_map={"": 0},
        ).eval()
        self._check()

    def _check(self):
        lease = read_lease()
        if admit(lease, self.uuid, time.time()) != self.lease_id:
            raise RuntimeError("lease changed")
        revision = getattr(self.model.config, "_commit_hash", None)
        health = self.model.device.type == "cuda" and not self.model.training
        profile = evaluate_cosmos_readiness(
            [COSMOS_MODEL_ID], backend_healthy=health, lease_receipt=lease,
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
        num_replicas=1, max_ongoing_requests=1, ray_actor_options={"num_gpus": 1}
    )(CosmosWorker).bind()
