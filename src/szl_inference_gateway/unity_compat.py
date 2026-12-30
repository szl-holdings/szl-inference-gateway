"""Offline compatibility checks for adding Nemotron Super to a live registry.

Compare two independent catalog captures. Require an exact cloud engine in the
candidate's regular or streaming Unity response. Never dispatch a prompt or authorize
traffic. Only aggregate counts and fixed result codes cross the CLI boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SUPER = "nemotron-3.5-super:cloud"
KIMI = "kimi-k3.1-pro:cloud"
CLOUD = "ollama-cloud"
LIMIT = 256 * 1024


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def _invalid(_value):
    raise ValueError("non-finite number")


def _load(path):
    with Path(path).open("rb") as source:
        raw = source.read(LIMIT + 1)
    if len(raw) > LIMIT:
        raise ValueError("size")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=_unique, parse_constant=_invalid)


def _name(value):
    return (isinstance(value, str) and 0 < len(value) <= 256 and value.isascii()
            and value.isprintable() and " " not in value)


def _identity(row):
    owned_by = row["owned_by"]
    engine = row.get("engine")
    route = row.get("route")
    noca_upstream_model = row.get("noca_upstream_model")

    if (route is None) != (noca_upstream_model is None):
        raise ValueError("route and noca_upstream_model must occur as a pair")
    if route is not None and (engine is None or owned_by != "szl-blackwell-gpu"):
        raise ValueError("route metadata requires engine and szl-blackwell-gpu ownership")

    return owned_by, engine, route, noca_upstream_model


def _catalog(doc):
    if (not isinstance(doc, dict) or set(doc) != {"object", "data"}
            or doc["object"] != "list" or not isinstance(doc["data"], list)
            or not 1 <= len(doc["data"]) <= 256):
        raise ValueError("catalog")
    rows = {}
    for entry in doc["data"]:
        if (not isinstance(entry, dict) or entry.get("object") != "model"
                or not {"id", "owned_by"} <= entry.keys()
                or entry.keys() - {"id", "object", "owned_by", "engine", "route", "noca_upstream_model"}
                or not all(_name(v) for v in entry.values()) or entry["id"] in rows):
            raise ValueError("row")
        rows[entry["id"]] = _identity(entry)
    return rows


def _cloud(rows, key):
    row = rows.get(key)
    return (row is not None and row[0] == CLOUD
            and row[1] in (None, key, key.removesuffix(":cloud")))


def compare(before, candidate):
    """Check that the only allowed addition is the exact Super cloud route."""
    current, proposed = _catalog(before), _catalog(candidate)
    removed = len(current.keys() - proposed.keys())
    changed = sum(proposed[k] != current[k] for k in current.keys() & proposed.keys())
    unexpected = len(proposed.keys() - current.keys() - {SUPER})
    required = _cloud(proposed, SUPER) and _cloud(proposed, KIMI)
    return {
        "before": len(current), "candidate": len(proposed),
        "removed": removed, "changed": changed, "unexpected": unexpected,
        "kimi_cloud": _cloud(proposed, KIMI), "super_cloud": _cloud(proposed, SUPER),
        "compatible": not (removed or changed or unexpected) and required,
    }


def _clean(obj):
    return isinstance(obj, dict) and not (
        {"error", "errors", "refusal", "tool_call", "tool_calls", "function_call", "delta"}
        & obj.keys()
    )


def _route(row, model):
    """Cross-check the reported engine and reject conflicting route metadata."""
    meta = row.get("szl")
    if not _clean(meta) or meta.get("engine") not in (model, model.removesuffix(":cloud")):
        return False
    return all(_route_fields(obj, model, meta["engine"]) for obj in (row, meta))


def _route_fields(obj, model, engine):
    return (obj.get("engine", engine) == engine and obj.get("model", model) == model
            and obj.get("owned_by", CLOUD) == CLOUD
            and obj.get("fallback", False) is False and obj.get("fallback_used", False) is False
            and not {"fallback_model", "fallback_engine", "route", "noca_upstream_model"} & obj.keys())


def check_reply(body, expected):
    """Validate a regular Super reply, retaining the legacy ID-optional format."""
    return _reply(body, expected, SUPER)


def _reply(body, expected, model):
    if (not _name(expected) or len(expected) < 16 or not _clean(body)
            or body.get("model") != model or body.get("object") != "chat.completion"
            or {"message", "response", "content", "text", "output"} & body.keys()):
        return False
    choices = body.get("choices")
    if not _route(body, model) or not isinstance(choices, list) or len(choices) != 1:
        return False
    item = choices[0]
    if (not _clean(item) or type(item.get("index")) is not int or item["index"] != 0
            or item.get("finish_reason") != "stop" or {"text", "content", "response"} & item.keys()):
        return False
    message = item.get("message")
    return (_clean(message) and not {"text", "response"} & message.keys()
            and all("szl" not in obj and _route_fields(obj, model, body["szl"]["engine"])
                    for obj in (item, message))
            and message.get("role") == "assistant"
            and message.get("content") == expected)


def _same_engine(labels, model):
    """Use one provider spelling for the entire response, including the usage event."""
    if not isinstance(labels, list) or not labels:
        return False
    first = labels[0]
    if not isinstance(first, str) or first not in (model, model.removesuffix(":cloud")):
        return False
    return all(isinstance(label, str) and label == first for label in labels)


def _usage_ok(usage):
    fields = {"prompt_tokens", "completion_tokens", "total_tokens"}
    return (isinstance(usage, dict) and set(usage) == fields
            and all(type(v) is int and v >= 0 for v in usage.values())
            and usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"])


def check_stream(capture, expected):
    """Check Unity's single-line SSE format. A partial stream is never a completion."""
    return _stream_id(capture, expected, SUPER) is not None


def _stream_id(capture, expected, model):
    if (not isinstance(capture, dict) or set(capture) != {"status", "content_type", "body"}
            or type(capture["status"]) is not int or capture["status"] != 200
            or capture["content_type"] not in ("text/event-stream", "text/event-stream; charset=utf-8")
            or not _name(expected) or len(expected) < 16 or not isinstance(capture["body"], str)):
        return None
    raw = capture["body"].replace("\r\n", "\n")
    if len(raw) > LIMIT or "\r" in raw or not raw.endswith("data: [DONE]\n\n"):
        return None
    frames = raw.removesuffix("data: [DONE]\n\n").split("\n\n")
    if frames[-1] or not 5 <= len(frames) <= 260:
        return None
    labels, pieces = [], []
    request_id = None
    for index, frame in enumerate(frames[:-1]):
        if not frame.startswith("data: ") or "\n" in frame:
            return None
        try:
            row = json.loads(frame[6:], object_pairs_hook=_unique, parse_constant=_invalid)
        except (ValueError, RecursionError):
            return None
        if (not isinstance(row, dict) or row.get("model") != model
                or row.get("object") != "chat.completion.chunk"
                or type(row.get("created")) is not int or row["created"] < 0
                or not _name(row.get("id")) or not _route(row, model)
                or not isinstance(row.get("choices"), list)):
            return None
        if request_id is None:
            request_id = row["id"]
        if row["id"] != request_id:
            return None
        labels.append(row["szl"].get("engine"))
        keys = {"id", "object", "created", "model", "choices", "szl"}
        if index == len(frames) - 2:
            if set(row) != keys | {"usage"} or row["choices"] or not _usage_ok(row["usage"]):
                return None
            continue
        if set(row) != keys or len(row["choices"]) != 1:
            return None
        choice = row["choices"][0]
        if (not isinstance(choice, dict) or set(choice) != {"index", "delta", "finish_reason"}
                or type(choice["index"]) is not int or choice["index"] != 0):
            return None
        delta, finish = choice["delta"], choice["finish_reason"]
        if index == len(frames) - 3:
            if finish != "stop" or delta != {}:
                return None
        elif finish is not None:
            return None
        elif index == 0:
            if delta != {"role": "assistant"}:
                return None
        elif (isinstance(delta, dict) and set(delta) == {"content"}
              and isinstance(delta["content"], str) and delta["content"]):
            pieces.append(delta["content"])
        else:
            return None
    if _same_engine(labels, model) and "".join(pieces) == expected:
        return request_id
    return None


def _capture_id(capture, expected, model):
    if not isinstance(capture, dict):
        return None
    if "content_type" in capture:
        return _stream_id(capture, expected, model)
    if (set(capture) != {"status", "body"} or type(capture["status"]) is not int
            or capture["status"] != 200 or not _reply(capture["body"], expected, model)):
        return None
    request_id = capture["body"].get("id")
    return request_id if _name(request_id) else None


def check_pair(captures, challenges):
    """Check both routes within one batch. Cross-batch freshness is external."""
    if any(not isinstance(doc, dict) or set(doc) != {KIMI, SUPER}
           for doc in (captures, challenges)):
        return False
    if challenges[KIMI] == challenges[SUPER]:
        return False
    kimi = _capture_id(captures[KIMI], challenges[KIMI], KIMI)
    super_id = _capture_id(captures[SUPER], challenges[SUPER], SUPER)
    return kimi is not None and super_id is not None and kimi != super_id


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--candidate", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reply", help="Independent status and Unity response body")
    mode.add_argument("--stream", help="Unity SSE capture with status, content_type and raw body")
    mode.add_argument("--pair", help="Independent Kimi and Super captures keyed by exact cloud ID")
    parser.add_argument("--challenge", help="Expected JSON string or, for --pair, map by cloud ID")
    args = parser.parse_args(argv)
    scope = "unity_pair" if args.pair is not None else "unity_catalog"
    result = {"scope": scope, "production_authorized": False,
              "payment_verified": False, "placement_verified": False}
    try:
        if (args.reply is None and args.stream is None and args.pair is None) != (args.challenge is None):
            raise ValueError("incomplete reply check")
        counts = compare(_load(args.before), _load(args.candidate))
        reply = None
        if args.reply is not None:
            capture, challenge = _load(args.reply), _load(args.challenge)
            if not isinstance(capture, dict) or set(capture) != {"status", "body"}:
                raise ValueError("invalid capture")
            reply = (type(capture["status"]) is int and capture["status"] == 200
                     and check_reply(capture["body"], challenge))
        if args.stream is not None:
            result["scope"] = "unity_stream"
            reply = check_stream(_load(args.stream), _load(args.challenge))
        if args.pair is not None:
            reply = check_pair(_load(args.pair), _load(args.challenge))
        result.update(counts, reply_matches=reply)
        if not counts["compatible"]:
            result["result"] = "CATALOG_MISMATCH"
        elif reply is None:
            result["result"] = "CATALOG_ONLY"
        elif reply:
            result["result"] = "RESPONSE_CONSISTENT"
        else:
            result["result"] = "RESPONSE_MISMATCH"
    except (OSError, ValueError, RecursionError):
        result["result"] = "INVALID_EVIDENCE"
    print(json.dumps(result, sort_keys=True))
    return 0 if result["result"] == "RESPONSE_CONSISTENT" else 2


if __name__ == "__main__":
    raise SystemExit(main())
