"""Digest-pinned Ollama catalog for the optional split text-origin profile."""

from __future__ import annotations

import http.client
import io
import json
import re
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime
from pathlib import Path

from .origin_allowlist import FOREVER_HOME, FOREVER_HOME_MODEL, OriginConfigError, PinnedOrigin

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
# Edge metadata requests have a five-second total timeout. Leave margin for
# edge→origin scheduling and serialization. No retries or stale cache.
CATALOG_BUDGET_SECONDS = 4.0
MAX_ACTIVE_CATALOG_OPERATIONS = 4
MIXED = "mixed"
BLACKWELL_LOCAL_ONLY = "blackwell-local-only"
PROFILES = (MIXED, BLACKWELL_LOCAL_ONLY)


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


def _remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise CatalogError("OLLAMA_CATALOG_DEADLINE")
    return seconds


class _DeadlineReader(io.RawIOBase):
    """Re-arm each actual socket read against the same absolute deadline.

    A normal socket timeout measures inactivity, allowing a trickling header
    or body to run indefinitely. BufferedReader/HTTPResponse retain stdlib
    HTTP framing while every underlying receive spends the remaining budget.
    """

    def __init__(self, sock: socket.socket, deadline: float):
        super().__init__()
        self.sock = sock
        self.deadline = deadline

    def readable(self):
        return True

    def readinto(self, buffer):
        self.sock.settimeout(_remaining(self.deadline))
        count = self.sock.recv_into(buffer)
        _remaining(self.deadline)
        return count


class _ResponseSocket:
    def __init__(self, sock: socket.socket, deadline: float):
        self.sock = sock
        self.deadline = deadline

    def makefile(self, mode):
        if mode != "rb":
            raise ValueError("unexpected response stream mode")
        return io.BufferedReader(_DeadlineReader(self.sock, self.deadline))


def _probe(pin: PinnedOrigin, deadline: float, *, route: str) -> dict:
    if route == "/health" and pin in (LOCAL, FOREVER_HOME):
        target, limit, invalid = "/health", 64 * 1024, "BACKEND_NOT_READY"
    elif route == "/v1/models" and pin == FOREVER_HOME:
        target, limit, invalid = "/v1/models", TAGS_LIMIT, "BACKEND_MODEL_MISMATCH"
    elif route == "/api/tags" and pin in (LOCAL, CLOUD):
        target, limit, invalid = "/api/tags", TAGS_LIMIT, "OLLAMA_CATALOG_UNAVAILABLE"
    else:
        raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
    if type(pin.port) is not int:
        raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
    # Literal loopback only: no resolver, redirects, or proxy environment.
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(_remaining(deadline))
            sock.connect(("127.0.0.1", pin.port))
            sock.settimeout(_remaining(deadline))
            sock.sendall(
                f"GET {target} HTTP/1.1\r\nHost: 127.0.0.1:{pin.port}\r\n"
                "Accept: application/json\r\nConnection: close\r\n\r\n".encode("ascii")
            )
            with http.client.HTTPResponse(_ResponseSocket(sock, deadline), method="GET") as response:
                response.begin()
                media = response.headers.get_all("Content-Type", [])
                lengths = response.headers.get_all("Content-Length", [])
                encodings = response.headers.get_all("Transfer-Encoding", [])
                if (response.status != 200 or len(media) != 1
                        or response.headers.get_content_type() != "application/json"
                        or len(lengths) > 1 or (lengths and not re.fullmatch(r"[0-9]+", lengths[0]))
                        or (encodings and (lengths or len(encodings) != 1 or not response.chunked))
                        or (response.length is not None and response.length > limit)):
                    raise CatalogError(invalid)
                raw = response.read(limit + 1)
                if len(raw) > limit or response.length not in (None, 0):
                    raise CatalogError(invalid)
            _remaining(deadline)
            body = _object(raw)
            _remaining(deadline)
            return body
    except TimeoutError as exc:
        raise CatalogError("OLLAMA_CATALOG_DEADLINE") from exc
    except (OSError, http.client.HTTPException) as exc:
        raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE") from exc
    except (ValueError, RecursionError) as exc:
        raise CatalogError(invalid) from exc


def _tags(pin: PinnedOrigin, deadline: float) -> list:
    rows = _probe(pin, deadline, route="/api/tags").get("models")
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise CatalogError("OLLAMA_CATALOG_UNAVAILABLE")
    _remaining(deadline)
    return rows


def require_profile_model(listing: dict) -> None:
    """Use the same exact ID and alias rule for readiness, display and dispatch."""
    rows = listing.get("data")
    if ("error" in listing or not isinstance(rows, list) or len(rows) != 1
            or not isinstance(rows[0], dict) or rows[0].get("id") != FOREVER_HOME_MODEL):
        raise ValueError("model mismatch")
    # llama.cpp can supply both OpenAI and Ollama inventories in one reply.
    if "models" in listing:
        companion = listing["models"]
        if (not isinstance(companion, list) or len(companion) != 1
                or not isinstance(companion[0], dict)
                or companion[0].get("name") != FOREVER_HOME_MODEL
                or companion[0].get("model") != FOREVER_HOME_MODEL):
            raise ValueError("companion model mismatch")
        rows = [rows[0], companion[0]]
    for row in rows:
        if ("error" in row or row.get("aliases", []) not in ([], [FOREVER_HOME_MODEL])
                or any(row.get(k, FOREVER_HOME_MODEL) != FOREVER_HOME_MODEL for k in ("id", "name", "model"))
                or ("meta" in row and not isinstance(row["meta"], dict))):
            raise ValueError("model mismatch")
        if "status" in row:
            state = row["status"]
            if (not isinstance(state, dict) or state.get("value") != "loaded" or "error" in state
                    or state.get("failed", False) is not False or state.get("evicted", False) is not False):
                raise ValueError("model unavailable")


def check_profile_inventory(deadline: float) -> None:
    listing = _probe(FOREVER_HOME, deadline, route="/v1/models")
    try:
        require_profile_model(listing)
    except ValueError as exc:
        raise CatalogError("BACKEND_MODEL_MISMATCH") from exc
    _remaining(deadline)


def check_backend_health(pin: PinnedOrigin) -> None:
    """Keep health and any required identity probe within a single budget."""
    deadline = time.monotonic() + CATALOG_BUDGET_SECONDS
    if _probe(pin, deadline, route="/health").get("status") != "ok":
        raise CatalogError("BACKEND_NOT_READY")
    _remaining(deadline)
    if pin == FOREVER_HOME:
        check_profile_inventory(deadline)


class OllamaCatalog:
    def __init__(self, pins: dict, *, profile: str = MIXED):
        if profile not in PROFILES:
            raise OriginConfigError("OLLAMA_CATALOG_PROFILE_INVALID")
        self.profile = profile
        self.placement = {
            name: pin for name, pin in PLACEMENT.items()
            if profile == MIXED or pin == LOCAL
        }
        if not isinstance(pins, dict) or set(pins) != set(self.placement) or any(
            not isinstance(value, str) or not DIGEST.fullmatch(value) or value == '0' * 64
            for value in pins.values()
        ):
            raise OriginConfigError("OLLAMA_CATALOG_PINS_INVALID")
        self.pins = dict(pins)
        # Each active mixed scan uses at most two joined workers. Fail fast
        # rather than queue unbounded scans on ThreadingHTTPServer.
        self._slots = threading.BoundedSemaphore(MAX_ACTIVE_CATALOG_OPERATIONS)

    @classmethod
    def load(cls, path: str, *, profile: str = MIXED) -> OllamaCatalog:
        try:
            with Path(path).open("rb") as stream:
                raw = stream.read(8193)
            if len(raw) > 8192:
                raise ValueError("pin file exceeds the size limit")
            return cls(_object(raw), profile=profile)
        except (OSError, ValueError, RecursionError) as exc:
            raise OriginConfigError("OLLAMA_CATALOG_PINS_INVALID") from exc

    def _verify(self, pin: PinnedOrigin, names: list[str], deadline: float) -> dict[str, dict]:
        rows = _tags(pin, deadline)
        verified = {}
        for name in names:
            _remaining(deadline)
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
        _remaining(deadline)
        return verified

    def models(self) -> dict:
        deadline = time.monotonic() + CATALOG_BUDGET_SECONDS
        if not self._slots.acquire(blocking=False):
            raise CatalogError("OLLAMA_CATALOG_BUSY")
        try:
            backends = {
                backend: [name for name, pin in self.placement.items() if pin == backend]
                for backend in dict.fromkeys(self.placement.values())
            }
            observed = {}
            if len(backends) == 1:
                backend, names = next(iter(backends.items()))
                observed.update(self._verify(backend, names, deadline))
            else:
                # Two fixed tasks share one absolute deadline. The socket
                # reader enforces it and the executor joins both (never
                # orphan threads or accept a late/partial result).
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [
                        pool.submit(self._verify, backend, names, deadline)
                        for backend, names in backends.items()
                    ]
                    try:
                        for future in futures:
                            observed.update(future.result(timeout=_remaining(deadline)))
                    except FutureTimeout as exc:
                        raise CatalogError("OLLAMA_CATALOG_DEADLINE") from exc
            data = []
            for name in self.placement:
                _remaining(deadline)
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
            _remaining(deadline)
            return {"object": "list", "data": data}
        finally:
            self._slots.release()

    def chat_origin(self, raw: bytes) -> PinnedOrigin:
        try:
            request = _object(raw)
        except (ValueError, RecursionError) as exc:
            raise CatalogError("OLLAMA_CHAT_BODY_INVALID", 400) from exc
        # Go's JSON decoder also matches model keys case-insensitively.
        if any(key.casefold() == "model" and key != "model" for key in request):
            raise CatalogError("OLLAMA_CHAT_BODY_INVALID", 400)
        name = request.get("model")
        if not isinstance(name, str) or name not in self.placement:
            raise CatalogError("OLLAMA_MODEL_NOT_ALLOWED", 404)
        pin = self.placement[name]
        if not self._slots.acquire(blocking=False):
            raise CatalogError("OLLAMA_CATALOG_BUSY")
        try:
            self._verify(pin, [name], time.monotonic() + CATALOG_BUDGET_SECONDS)
            return pin
        finally:
            self._slots.release()
