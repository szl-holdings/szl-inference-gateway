"""Loopback origin proxy that enforces PAYMENT-CONTEXT before paid inference."""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from szl_inference_gateway.ollama_catalog import MAX_ACTIVE_CATALOG_OPERATIONS, check_backend_health  # noqa: E402
from szl_inference_gateway.origin_allowlist import (  # noqa: E402
    FOREVER_HOME,
    FOREVER_HOME_MODEL,
    OriginConfigError,
    PinnedOrigin,
    assess_redirect,
    resolve_pinned_origin,
)
from szl_inference_gateway.ollama_catalog import CLOUD, LOCAL, MIXED, PROFILES, CatalogError, OllamaCatalog  # noqa: E402
from szl_inference_gateway.origin_gate import (  # noqa: E402
    ReplayCache,
    authorize_payment_context,
    load_origin_gate_secret,
)
from szl_inference_gateway.payment_context_shadow import (  # noqa: E402
    MAX_JWKS_BYTES,
    EvidenceHold,
    _pinned_keys,
)
from szl_inference_gateway.replay_store import SQLiteReplayCache  # noqa: E402
from szl_inference_gateway.cosmos_wire import checked_response, parse_request  # noqa: E402

MESSAGE_LIMIT = 1_048_576
BODY_READ_BUDGET_SECONDS = 5.0
BODY_READ_CHUNK = 65_536


def _json(status: int, body: dict) -> tuple[int, bytes, str]:
    payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
    return status, payload, "application/json"


PROFILE_BODY_LIMIT = 16_384
PROFILE_TOKEN_LIMIT = 256


def _profile_json(raw: bytes) -> dict:
    """Decode an unambiguous UTF-8 object without altering the signed bytes."""
    def pairs(items):
        obj = dict(items)
        if len(obj) != len(items):
            raise ValueError("duplicate field")
        return obj

    def reject_constant(_):
        raise ValueError("invalid number")

    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_constant=reject_constant)
    except RecursionError as exc:
        raise ValueError("invalid depth") from exc
    if not isinstance(data, dict) or "error" in data:
        raise ValueError("invalid object")
    return data


def _profile_chat(payload: bytes) -> None:
    """Bound the shared profile to one non-streaming text completion."""
    if len(payload) > PROFILE_BODY_LIMIT:
        raise ValueError("request too large")
    data = _profile_json(payload)
    if (data.keys() - {"model", "messages", "max_tokens", "stream"}
            or data.get("model") != FOREVER_HOME_MODEL
            or data.get("stream", False) is not False):
        raise ValueError("unsupported request")
    limit = data.get("max_tokens")
    if type(limit) is not int or not 1 <= limit <= PROFILE_TOKEN_LIMIT:
        raise ValueError("invalid output limit")
    messages = data.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 32:
        raise ValueError("invalid messages")
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {"role", "content"}
                or message["role"] not in ("system", "user", "assistant")
                or not isinstance(message["content"], str) or not message["content"].strip()):
            raise ValueError("invalid message")
        message["content"].encode("utf-8")


def _profile_completion(payload: bytes) -> None:
    result = _profile_json(payload)
    choices = result.get("choices")
    if (result.get("model") != FOREVER_HOME_MODEL or not isinstance(choices, list)
            or len(choices) != 1 or not isinstance(choices[0], dict)
            or not isinstance(choices[0].get("message"), dict)
            or choices[0]["message"].get("role") != "assistant"
            or not isinstance(choices[0]["message"].get("content"), str)):
        raise ValueError("invalid completion")


def _profile_models(raw: bytes) -> bytes:
    """Publish only the pinned model ID. Refuse any other backend catalog.

    The llama-server reply also carries file, architecture and runtime details.
    """
    rows = _profile_json(raw).get("data")
    if (not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict)
            or rows[0].get("id") != FOREVER_HOME_MODEL
            or rows[0].get("aliases", []) not in ([], [FOREVER_HOME_MODEL])):
        raise ValueError("model mismatch")
    listed = {"object": "list", "data": [{"id": FOREVER_HOME_MODEL, "object": "model"}]}
    return json.dumps(listed, separators=(",", ":")).encode("utf-8")


class OriginHandler(BaseHTTPRequestHandler):
    server_version = "szl-origin-gate/1"
    protocol_version = "HTTP/1.1"

    def _send(self, status: int, payload: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        if status == 503:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(payload)

    def _deny(self, reason: str, status: int = 403) -> None:
        code, payload, kind = _json(status, {"admission": {"state": "HOLD", "reason": reason}})
        self._send(code, payload, kind)

    def _backend(self, method: str, path: str, body: bytes | None = None) -> None:
        # Re-bind to literals so the outbound request-target is not the
        # caller's string, even when the caller already compared it.
        if path == "/health":
            safe_path = "/health"
            pin = self.server.pin
        elif path == "/v1/models":
            safe_path = "/v1/models"
            pin = self.server.pin
        elif path == "/v1/chat/completions":
            safe_path = "/v1/chat/completions"
            pin = self.server.pin
            if self.server.ollama_catalog is not None:
                try:
                    pin = self.server.ollama_catalog.chat_origin(body or b"")
                except CatalogError as exc:
                    self._deny(exc.reason, exc.status)
                    return
        elif path == "/v1/cosmos/generate":
            safe_path = "/generate"
            pin = self.server.cosmos_pin
            if pin is None:
                self._deny("COSMOS_BACKEND_UNCONFIGURED", 503)
                return
        else:
            self._deny("ROUTE_NOT_EXPOSED", 404)
            return
        if pin.scheme != "http" or pin.host != "127.0.0.1" or type(pin.port) is not int:
            self._deny("ORIGIN_NOT_ALLOWLISTED", 502)
            return
        profiled = pin == FOREVER_HOME
        long_chat = self.server.ollama_catalog is not None or profiled
        timeout = 180 if long_chat and safe_path == "/v1/chat/completions" else 10
        conn = http.client.HTTPConnection("127.0.0.1", pin.port, timeout=timeout)
        try:
            headers = {"Connection": "close"}
            if body is not None:
                headers["Content-Type"] = self.headers.get("Content-Type", "application/json")
                headers["Content-Length"] = str(len(body))
            conn.request(method, safe_path, body=body, headers=headers)
            response = conn.getresponse()
            if 300 <= response.status < 400:
                location = response.getheader("Location") or ""
                assess_redirect(location, pin=pin)
                response.read(MESSAGE_LIMIT + 1)
                payload = None
            else:
                payload = response.read(MESSAGE_LIMIT + 1)
        except (OSError, http.client.HTTPException):
            self._deny("BACKEND_UNAVAILABLE", 503)
            return
        finally:
            conn.close()

        # The upstream exchange is complete. A client write failure must never
        # generate a second HTTP response or be classified as a backend error.
        if payload is None:
            self._deny("BACKEND_REDIRECT_REJECTED", 502)
            return
        if len(payload) > MESSAGE_LIMIT:
            self._deny("BACKEND_RESPONSE_TOO_LARGE", 502)
            return
        if safe_path == "/generate":
            if response.status != 200:
                self._deny("COSMOS_BACKEND_UNAVAILABLE", 503)
                return
            try:
                media = response.headers.get_all("Content-Type", [])
                if len(media) != 1 or media[0].split(";", 1)[0].strip().lower() != "application/json":
                    raise ValueError("invalid media")
                payload = checked_response(payload)
            except ValueError:
                self._deny("COSMOS_RESPONSE_UNVERIFIED", 502)
                return
            content_type = "application/json"
        elif profiled and safe_path == "/v1/chat/completions":
            if response.status != 200 or response.headers.get_content_type() != "application/json":
                self._deny("PROFILE_COMPLETION_UNAVAILABLE", 502)
                return
            try:
                _profile_completion(payload)
            except ValueError:
                self._deny("PROFILE_COMPLETION_UNVERIFIED", 502)
                return
            content_type = "application/json"
        elif profiled and safe_path == "/v1/models":
            if response.status != 200:
                self._deny("BACKEND_UNAVAILABLE", 503)
                return
            try:
                payload = _profile_models(payload)
            except (ValueError, KeyError, TypeError, RecursionError):
                self._deny("BACKEND_MODEL_MISMATCH", 503)
                return
            content_type = "application/json"
        else:
            content_type = response.getheader("Content-Type", "application/json")
        self._send(response.status, payload, content_type)

    def _default_readyz(self) -> None:
        """Default single-backend readiness: probe only the pinned loopback /health.

        Reports backend reachability and never claims execution qualification.
        """
        pin = self.server.pin
        ready = False
        reason = "BACKEND_UNAVAILABLE"
        if pin not in (LOCAL, FOREVER_HOME):
            reason = "ORIGIN_NOT_ALLOWLISTED"
        elif not self.server.health_slots.acquire(blocking=False):
            reason = "BACKEND_PROBE_BUSY"
        else:
            try:
                check_backend_health(pin)
                ready = True
            except CatalogError as exc:
                if exc.reason == "BACKEND_NOT_READY":
                    reason = exc.reason
                elif exc.reason == "OLLAMA_CATALOG_DEADLINE":
                    reason = "BACKEND_PROBE_DEADLINE"
            finally:
                self.server.health_slots.release()
        body = {
            "status": "ok" if ready else "not_ready",
            "scope": "backend_health_only",
            "backend_ready": ready,
            "execution_qualified": False,
        }
        if not ready:
            body["admission"] = {"state": "HOLD", "reason": reason}
        self._send(*_json(200 if ready else 503, body))

    def do_GET(self) -> None:
        if self.path == "/livez":
            # Process-only in every mode; performs no backend or daemon lookup.
            self._send(*_json(200, {"status": "ok", "scope": "process_only"}))
            return
        if self.server.ollama_catalog is None and self.path == "/readyz":
            self._default_readyz()
            return
        if self.server.ollama_catalog is not None and self.path in ("/health", "/v1/models", "/readyz"):
            try:
                models = self.server.ollama_catalog.models()
            except CatalogError as exc:
                if self.path == "/readyz":
                    self._send(*_json(exc.status, {
                        "status": "not_ready", "scope": "catalog_metadata_only",
                        "profile": self.server.ollama_catalog.profile,
                        "catalog_ready": False,
                        "execution_qualified": False,
                        "admission": {"state": "HOLD", "reason": exc.reason},
                    }))
                else:
                    self._deny(exc.reason, exc.status)
                return
            if self.path == "/readyz":
                self._send(*_json(200, {
                    "status": "ok", "scope": "catalog_metadata_only",
                    "profile": self.server.ollama_catalog.profile,
                    "catalog_ready": True,
                    "execution_qualified": False,
                    "model_count": len(models["data"]),
                }))
            else:
                self._send(*_json(200, models if self.path == "/v1/models" else {"status": "ok"}))
            return
        if self.path == "/health":
            self._backend("GET", "/health")
            return
        if self.path == "/v1/models":
            self._backend("GET", "/v1/models")
            return
        self._deny("ROUTE_NOT_EXPOSED", 404)

    def _reject_unread_body(self, reason: str, status: int) -> None:
        # A rejected or partly consumed request must never be followed by
        # another request on the same HTTP/1.1 stream.
        self.close_connection = True
        self._deny(reason, status)

    def _read_post_body(self, limit: int = MESSAGE_LIMIT) -> bytes | None:
        if self.headers.get_all("Transfer-Encoding"):
            self._reject_unread_body("REQUEST_BODY_AMBIGUOUS", 400)
            return None
        lengths = self.headers.get_all("Content-Length") or []
        if len(lengths) != 1:
            self._reject_unread_body("REQUEST_LENGTH_INVALID", 400)
            return None
        literal = lengths[0].strip(" \t")
        if not literal or len(literal) > 16 or not literal.isascii() or not literal.isdigit():
            self._reject_unread_body("REQUEST_LENGTH_INVALID", 400)
            return None
        length = int(literal)
        if length > limit:
            self._reject_unread_body("REQUEST_BODY_TOO_LARGE", 413)
            return None
        if length == 0:
            return b""

        # read1 consumes buffered bytes or performs at most one underlying
        # read; a per-call socket timeout alone is not a total-body deadline.
        deadline = time.monotonic() + BODY_READ_BUDGET_SECONDS
        chunks = bytearray()
        prior_timeout = self.connection.gettimeout()
        reason = None
        try:
            while len(chunks) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = ("REQUEST_BODY_DEADLINE", 408)
                    break
                self.connection.settimeout(remaining)
                part = self.rfile.read1(min(BODY_READ_CHUNK, length - len(chunks)))
                if not part:
                    reason = ("REQUEST_BODY_TRUNCATED", 400)
                    break
                chunks.extend(part)
                if time.monotonic() >= deadline:
                    reason = ("REQUEST_BODY_DEADLINE", 408)
                    break
        except TimeoutError:
            reason = ("REQUEST_BODY_DEADLINE", 408)
        except OSError:
            reason = ("REQUEST_BODY_TRUNCATED", 400)
        finally:
            try:
                self.connection.settimeout(prior_timeout)
            except OSError:
                reason = ("REQUEST_BODY_TRUNCATED", 400)
        if reason is not None:
            self._reject_unread_body(*reason)
            return None
        return bytes(chunks)

    def do_POST(self) -> None:
        if self.path == "/v1/chat/completions":
            safe_path = "/v1/chat/completions"
        elif self.path == "/v1/cosmos/generate":
            safe_path = "/v1/cosmos/generate"
        else:
            self._reject_unread_body("ROUTE_NOT_EXPOSED", 404)
            return
        slot = (getattr(self.server, "profile_slot", None)
                if safe_path == "/v1/chat/completions" else None)
        body = self._read_post_body(PROFILE_BODY_LIMIT) if slot is not None else self._read_post_body()
        if body is None:
            return
        if safe_path == "/v1/cosmos/generate":
            # One private replica. Reject overload before consuming a signed
            # context. Only the normal paid path can authorize a forward.
            if not self.server.cosmos_slot.acquire(blocking=False):
                self._deny("COSMOS_ORIGIN_BUSY", 503)
                return
            try:
                self._paid_post(safe_path, body)
            finally:
                self.server.cosmos_slot.release()
            return
        if slot is not None:
            # Reject overload before spending a signed payment context.
            if not slot.acquire(blocking=False):
                self._deny("PROFILE_ORIGIN_BUSY", 503)
                return
            try:
                self._paid_post(safe_path, body)
            finally:
                slot.release()
            return
        self._paid_post(safe_path, body)

    def _paid_post(self, safe_path: str, body: bytes) -> None:
        gate = authorize_payment_context(
            self.headers,
            method="POST",
            path=self.path,
            now_unix=int(time.time()),
            jwks_bytes=self.server.jwks_bytes,
            expected_jwks_sha256=self.server.jwks_sha256,
            replay_cache=self.server.replay_cache,
            body=body,
            origin_gate_secret=load_origin_gate_secret(),
        )
        if gate["inference_forward_authorized"] is not True:
            self._deny(gate["reason"] or "PAYMENT_CONTEXT_DENIED")
            return
        if safe_path == "/v1/cosmos/generate":
            if self.server.cosmos_pin is None:
                self._deny("COSMOS_BACKEND_UNCONFIGURED", 503)
                return
            if self.headers.get_content_type() != "application/json":
                self._deny("COSMOS_JSON_REQUIRED", 415)
                return
            try:
                parse_request(body)
            except ValueError:
                self._deny("COSMOS_INPUT_INVALID", 400)
                return
        if safe_path == "/v1/chat/completions" and self.server.pin == FOREVER_HOME:
            media = self.headers.get_all("Content-Type", [])
            if len(media) != 1 or self.headers.get_content_type() != "application/json":
                self._deny("PROFILE_JSON_REQUIRED", 415)
                return
            try:
                _profile_chat(body)
            except ValueError:
                self._deny("PROFILE_CHAT_INVALID", 400)
                return
            if not self._profile_inventory_matches():
                self._deny("BACKEND_MODEL_MISMATCH", 503)
                return
        self._shadow_observe(body)
        self._backend("POST", safe_path, body)

    def _profile_inventory_matches(self) -> bool:
        conn = http.client.HTTPConnection("127.0.0.1", FOREVER_HOME.port, timeout=5)
        try:
            conn.request("GET", "/v1/models", headers={"Connection": "close"})
            with conn.getresponse() as response:
                if response.status != 200 or response.headers.get_content_type() != "application/json":
                    return False
                payload = response.read(MESSAGE_LIMIT + 1)
                if len(payload) > MESSAGE_LIMIT:
                    return False
                _profile_models(payload)
            return True
        except (OSError, http.client.HTTPException, ValueError):
            return False
        finally:
            conn.close()

    def _shadow_observe(self, body: bytes) -> None:
        # Observer-only prefix-locality record. Disabled unless a local
        # observation file is configured; its result is never read by
        # authorization, routing, backend choice, or the single forward, and
        # any failure is swallowed so proxy behaviour is unchanged.
        path = os.environ.get("ORIGIN_PREFIX_LOCALITY_SHADOW_FILE")
        if not path:
            return
        try:
            from szl_inference_gateway.prefix_locality import shadow_observe

            # Non-blocking open plus a regular-file check: a FIFO or device
            # must never stall the request before the forward.
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
            try:
                import stat

                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    return
                observation = json.loads(os.read(fd, MESSAGE_LIMIT + 1))
            finally:
                os.close(fd)
            shadow_observe(observation, getattr(self.server, "prefix_locality_sink", None))
        except Exception:
            pass

    def log_message(self, *_args) -> None:
        if os.environ.get("ORIGIN_GATE_VERBOSE") == "1":
            super().log_message(*_args)


def _validate_ports(pin: PinnedOrigin, listen_port: int, cosmos_port: int | None,
                    catalog: OllamaCatalog | None) -> None:
    """Validate the same resolved ports before setup and before binding."""
    if type(listen_port) is not int or not 0 <= listen_port <= 65535:
        raise OriginConfigError("ORIGIN_LISTEN_PORT_INVALID")
    if cosmos_port is not None and (
        type(cosmos_port) is not int or not 1024 <= cosmos_port <= 65535
        or cosmos_port in (listen_port, pin.port)
    ):
        raise OriginConfigError("COSMOS_BACKEND_PORT_INVALID")
    if catalog is not None and (
        pin != LOCAL or listen_port in (LOCAL.port, CLOUD.port)
        or cosmos_port in (LOCAL.port, CLOUD.port)
    ):
        raise OriginConfigError("OLLAMA_CATALOG_PORT_CONFLICT")
    if listen_port == pin.port:
        raise OriginConfigError("ORIGIN_LISTEN_PORT_CONFLICT")


def _port_value(explicit: int | None, name: str, default: int | None, reason: str) -> int | None:
    if explicit is not None:
        return explicit
    raw = os.environ.get(name)
    if raw is None or (not raw and default is None):
        return default
    try:
        return int(raw)
    except ValueError:
        raise OriginConfigError(reason) from None


class OriginServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, *, backend_port: int, jwks_bytes: bytes, jwks_sha256: str, cosmos_backend_port: int | None = None, ollama_catalog: OllamaCatalog | None = None, replay_db: str | None = None, profile: str | None = None):
        pin = resolve_pinned_origin(
            profile,
            backend_port,
            env_port=None,
            entrypoint=Path(__file__).resolve().parent / "entrypoint.sh",
        )
        if profile is not None and (cosmos_backend_port is not None or ollama_catalog is not None):
            raise OriginConfigError("ORIGIN_PROFILE_CONFLICT")
        _validate_ports(pin, address[1], cosmos_backend_port, ollama_catalog)
        self.health_slots = threading.BoundedSemaphore(MAX_ACTIVE_CATALOG_OPERATIONS)
        self.cosmos_slot = threading.BoundedSemaphore(1)
        self.profile_slot = threading.BoundedSemaphore(1) if pin == FOREVER_HOME else None
        self.ollama_catalog = ollama_catalog
        self.replay_cache = ReplayCache() if replay_db is None else SQLiteReplayCache(replay_db)
        super().__init__(address, handler)
        self.pin = pin
        self.backend_port = pin.port
        self.cosmos_pin = (
            PinnedOrigin(scheme="http", host="127.0.0.1", port=cosmos_backend_port)
            if cosmos_backend_port is not None else None
        )
        self.jwks_bytes = jwks_bytes
        self.jwks_sha256 = jwks_sha256


def validate_paid_config(jwks: bytes, digest: str) -> None:
    """Validate local admission inputs without a listener, request or token."""
    if load_origin_gate_secret() is None:
        raise EvidenceHold("ORIGIN_GATE_KEY_UNAVAILABLE")

    keys = _pinned_keys(jwks, digest)
    try:
        from jwt import PyJWK

        for key in keys.values():
            PyJWK.from_dict(key)
    except Exception:
        # Verifier import and conversion failures must not disclose key material.
        raise EvidenceHold("JWT_VERIFIER_UNAVAILABLE") from None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen-host", default=os.environ.get("ORIGIN_GATE_HOST", "127.0.0.1"))
    parser.add_argument("--listen-port", type=int)
    parser.add_argument("--backend-port", type=int, default=None)
    parser.add_argument("--profile", default=os.environ.get("ORIGIN_PROFILE"),
                        help="Named single-backend deployment; omitted keeps the recipe backend.")
    parser.add_argument("--cosmos-backend-port", type=int)
    parser.add_argument("--ollama-catalog", default=os.environ.get("ORIGIN_OLLAMA_CATALOG_FILE"))
    parser.add_argument(
        "--ollama-profile", choices=PROFILES, default=os.environ.get("ORIGIN_OLLAMA_PROFILE"),
        help="Explicit catalog policy; omitted selects the existing mixed profile with a catalog file.",
    )
    parser.add_argument("--replay-db", default=os.environ.get("ORIGIN_REPLAY_DB"),
                        help="Absolute path to a provisioned single-host payment replay ledger.")
    parser.add_argument("--require-ready-catalog", action="store_true",
                        help="Require a complete mixed catalog and durable paid gate before binding.")
    paid = parser.add_mutually_exclusive_group()
    paid.add_argument("--check-paid-config", action="store_true",
                      help="Validate local payment keys and exit before opening a listener.")
    paid.add_argument("--require-paid-config", action="store_true",
                      help="Require local payment keys to validate before listening.")
    args = parser.parse_args()
    try:
        args.listen_port = _port_value(
            args.listen_port, "ORIGIN_GATE_PORT", 11434, "ORIGIN_LISTEN_PORT_INVALID"
        )
        args.cosmos_backend_port = _port_value(
            args.cosmos_backend_port, "COSMOS_BACKEND_PORT", None, "COSMOS_BACKEND_PORT_INVALID"
        )
        if args.ollama_profile is not None and args.ollama_catalog is None:
            raise OriginConfigError("OLLAMA_CATALOG_PROFILE_REQUIRES_PINS")
        catalog = (
            OllamaCatalog.load(
                args.ollama_catalog, profile=MIXED if args.ollama_profile is None else args.ollama_profile
            )
            if args.ollama_catalog is not None else None
        )
        if args.profile is not None and (args.cosmos_backend_port is not None or catalog is not None):
            raise OriginConfigError("ORIGIN_PROFILE_CONFLICT")
        pin = resolve_pinned_origin(
            args.profile,
            args.backend_port,
            env_port=os.environ.get("ORIGIN_BACKEND_PORT"),
            entrypoint=Path(__file__).resolve().parent / "entrypoint.sh",
        )
        _validate_ports(pin, args.listen_port, args.cosmos_backend_port, catalog)
    except OriginConfigError as exc:
        raise SystemExit(exc.reason) from None
    if args.require_ready_catalog and (
        not args.require_paid_config or not args.replay_db or catalog is None
        or catalog.profile != MIXED or (args.listen_host, args.listen_port) != ("127.0.0.1", 11434)
    ):
        raise SystemExit("MIXED_ORIGIN_CONFIG_REQUIRED")
    jwks_file = os.environ.get("PAYMENT_CONTEXT_JWKS_FILE", "")
    jwks_sha256 = os.environ.get("PAYMENT_CONTEXT_JWKS_SHA256", "")
    if not jwks_file or not jwks_sha256:
        raise SystemExit("PAYMENT_CONTEXT_GATE_CONFIG_REQUIRED")
    try:
        with Path(jwks_file).open("rb") as stream:
            jwks = stream.read(MAX_JWKS_BYTES + 1)
    except OSError as exc:
        raise SystemExit("PAYMENT_CONTEXT_JWKS_UNAVAILABLE") from exc

    try:
        validate_paid_config(jwks, jwks_sha256)
    except EvidenceHold as exc:
        if args.check_paid_config or args.require_paid_config:
            raise SystemExit(str(exc)) from None
        # A partially usable key set must never enable paid requests in metadata mode.
        jwks = b""
        status = "metadata_only"
    else:
        if args.check_paid_config:
            print(json.dumps({"paid_config": "validated"}))
            return
        status = "ready"

    if args.require_ready_catalog:
        try:
            catalog.models()
        except CatalogError as exc:
            raise SystemExit(exc.reason) from None

    server = OriginServer(
        (args.listen_host, args.listen_port),
        OriginHandler,
        backend_port=pin.port,
        cosmos_backend_port=args.cosmos_backend_port,
        replay_db=args.replay_db,
        ollama_catalog=catalog,
        profile=args.profile,
        jwks_bytes=jwks,
        jwks_sha256=jwks_sha256,
    )
    print(json.dumps({"origin_gate": status, "listen_port": args.listen_port, "backend_port": pin.port}), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
