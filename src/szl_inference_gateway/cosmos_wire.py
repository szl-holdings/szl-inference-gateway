"""Bounded wire format shared by the origin proxy and Cosmos worker."""
from __future__ import annotations

import base64
import json

from .cosmos_profile import COSMOS_MODEL_ID, COSMOS_MODEL_SHA

MAX_IMAGE = 640 * 1024
MAX_TOKENS = 48


def _unique(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate field")
        fields[key] = value
    return fields


def _object(raw: bytes) -> dict:
    try:
        result = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("invalid nesting") from exc
    if type(result) is not dict:
        raise ValueError("object required")
    return result


def _text(value: object, limit: int) -> bool:
    if type(value) is not str or not value.strip() or len(value) > limit or "\x00" in value:
        return False
    value.encode("utf-8")
    return True


def parse_request(raw: bytes) -> tuple[bytes, str, int]:
    if len(raw) > 1_048_576:
        raise ValueError("oversize")
    obj = _object(raw)
    if set(obj) != {"image_b64", "prompt", "max_new_tokens"}:
        raise ValueError("unexpected input")
    limit, prompt, encoded = obj["max_new_tokens"], obj["prompt"], obj["image_b64"]
    if type(limit) is not int or not 1 <= limit <= MAX_TOKENS:
        raise ValueError("token limit")
    if not _text(prompt, 1024) or prompt != prompt.strip() or type(encoded) is not str:
        raise ValueError("invalid input")
    image = base64.b64decode(encoded, validate=True)
    if len(image) > MAX_IMAGE or base64.b64encode(image).decode("ascii") != encoded:
        raise ValueError("image encoding")
    if not image.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")):
        raise ValueError("image type")
    return image, prompt, limit


def checked_response(raw: bytes) -> bytes:
    data = _object(raw)
    if (set(data) != {"model", "revision", "answer", "fallback"}
            or data["model"] != COSMOS_MODEL_ID or data["revision"] != COSMOS_MODEL_SHA
            or data["fallback"] is not False or not _text(data["answer"], 4096)):
        raise ValueError("unverified output")
    return json.dumps(data, separators=(",", ":")).encode()
