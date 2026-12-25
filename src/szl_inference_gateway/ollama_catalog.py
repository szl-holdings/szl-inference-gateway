"""Digest-pinned Ollama catalog for the optional split text-origin profile."""

from __future__ import annotations

import http.client
import json
import re
from datetime import datetime
from pathlib import Path

from .origin_allowlist import OriginConfigError, PinnedOrigin

# Only these two loopback sockets are admitted for this profile. Operator
# configuration records manifest digests, never hosts, ports or replacement IDs.
LOCAL = PinnedOrigin("http", "127.0.0.1", 11435)
CLOUD = PinnedOrigin("http", "127.0.0.1", 11436)
PLACEMENT = {
    "qwen2.5-coder:32b": LOCAL,
    "kimi-k3.1-pro:cloud": CLOUD,
    "qwen3:4b-instruct": LOCAL,
    "nemotron-3.5-super:cloud": CLOUD,
    "ministral-3:3b": LOCAL,
    "Qwen/Qwen2.5-Coder-1.5B-Instruct:latest": LOCAL,
    "qwen2.5-coder:1.5b": LOCAL,
    "llama3.1:8b": LOCAL,
}
DIGEST = re.compile(r"[0-9a-f]{64}")
TAGS_LIMIT = 1_048_576


class CatalogError(Exception):
    def __init__(self, reason: str, status: int = 503):
        super().__init__(reason)
        self.status = status
        self.reason = reason


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _object(raw: bytes) -> dict:
    def nonfinite(_value):
        raise ValueError("non-finite JSON number")

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=nonfinite)
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return value


def _tags(pin: PinnedOrigin) -> list:
    connection = http.client.HTTPConnection("127.0.0.1", pin.port, timeout=5)
    try:
        connection.request("GET", "/api/tags", headers={"Accept": "application/json"})
        response = connection.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "application/json":
            raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
        raw = response.read(TAGS_LIMIT + 1)
        if len(raw) > TAGS_LIMIT:
            raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
        rows = _object(raw).get("models")
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
        return rows
    except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
        raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE") from exc
    finally:
        connection.close()


class OllamaCatalog:
    def __init__(self, pins: dict):
        if set(pins) != set(PLACEMENT) or any(
            not isinstance(value, str) or not DIGEST.fullmatch(value) for value in pins.values()
        ):
            raise OriginConfigError("OLLAMA_CATALOG_PINS_INVALID")
        self.pins = dict(pins)

    @classmethod
    def load(cls, path: str) -> OllamaCatalog:
        try:
            with Path(path).open("rb") as stream:
                raw = stream.read(8193)
            if len(raw) > 8192:
                raise ValueError("pin file exceeds the size limit")
            return cls(_object(raw))
        except (OSError, ValueError, RecursionError) as exc:
            raise OriginConfigError("OLLAMA_CATALOG_PINS_INVALID") from exc

    def _verify(self, pin: PinnedOrigin, names: list[str]) -> dict[str, dict]:
        rows = _tags(pin)
        verified = {}
        for name in names:
            matches = [row for row in rows if row.get("name") == name or row.get("model") == name]
            if len(matches) != 1:
                raise CatalogError("OLLAMA_MODEL_PIN_UNAVAILABLE")
            row = matches[0]
            if (row.get("name") != name or row.get("model") != name
                    or row.get("digest") != self.pins[name]):
                raise CatalogError("OLLAMA_MODEL_PIN_UNAVAILABLE")

            if pin == CLOUD:
                if row.get("remote_host") != "https://ollama.com" or row.get("remote_model") != name.removesuffix(":cloud"):
                    raise CatalogError("OLLAMA_MODEL_ORIGIN_MISMATCH")
            elif row.get("remote_host") or row.get("remote_model"):
                raise CatalogError("OLLAMA_MODEL_ORIGIN_MISMATCH")
            verified[name] = row
        return verified

    def models(self) -> dict:
        observed = {}
        for backend in (LOCAL, CLOUD):
            observed.update(self._verify(backend, [name for name, pin in PLACEMENT.items() if pin == backend]))
        data = []
        for name in PLACEMENT:
            row = observed[name]
            try:
                modified = datetime.fromisoformat(row["modified_at"])
                if modified.utcoffset() is None:
                    raise ValueError("missing timezone")
                created = int(modified.timestamp())
            except (KeyError, ValueError, TypeError, OverflowError, OSError) as exc:
                raise CatalogError("OLLAMA_MODEL_TIMESTAMP_UNAVAILABLE") from exc
            owner = name.split("/", 1)[0] if "/" in name else "library"
            data.append({"id": name, "object": "model", "owned_by": owner,
                         "created": created, "digest": self.pins[name]})
        return {"object": "list", "data": data}

    def chat_origin(self, raw: bytes) -> PinnedOrigin:
        try:
            request = _object(raw)
        except (ValueError, RecursionError) as exc:
            raise CatalogError("OLLAMA_CHAT_BODY_INVALID", 400) from exc
        # Go's JSON decoder also matches model keys case-insensitively.
        if any(key.casefold() == "model" and key != "model" for key in request):
            raise CatalogError("OLLAMA_CHAT_BODY_INVALID", 400)
        name = request.get("model")
        if not isinstance(name, str) or name not in PLACEMENT:
            raise CatalogError("OLLAMA_MODEL_NOT_ALLOWED", 404)
        pin = PLACEMENT[name]
        self._verify(pin, [name])
        return pin
