"""Offline compatibility checks for adding Nemotron Super to a live registry.

Compare two independent catalog captures. Require an exact cloud engine in the
candidate's non-streaming Unity response. Never dispatch a prompt or authorize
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


def check_reply(body, expected):
    """Check the reported engine as well as the echoed request ID."""
    if (not _name(expected) or len(expected) < 16 or not _clean(body)
            or body.get("model") != SUPER or body.get("object") != "chat.completion"
            or {"message", "response", "content", "text", "output"} & body.keys()):
        return False
    meta, choices = body.get("szl"), body.get("choices")
    if (not _clean(meta) or meta.get("engine") not in (SUPER, SUPER.removesuffix(":cloud"))
            or not isinstance(choices, list) or len(choices) != 1):
        return False
    item = choices[0]
    if (not _clean(item) or type(item.get("index")) is not int or item["index"] != 0
            or item.get("finish_reason") != "stop" or {"text", "content", "response"} & item.keys()):
        return False
    message = item.get("message")
    return (_clean(message) and not {"text", "response"} & message.keys()
            and message.get("role") == "assistant"
            and message.get("content") == expected)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--reply", help="Independent status and Unity response body")
    parser.add_argument("--challenge", help="File containing the expected single-use JSON string")
    args = parser.parse_args(argv)
    result = {"scope": "unity_catalog", "production_authorized": False,
              "payment_verified": False, "placement_verified": False}
    try:
        if (args.reply is None) != (args.challenge is None):
            raise ValueError("incomplete reply check")
        counts = compare(_load(args.before), _load(args.candidate))
        reply = None
        if args.reply is not None:
            capture, challenge = _load(args.reply), _load(args.challenge)
            if not isinstance(capture, dict) or set(capture) != {"status", "body"}:
                raise ValueError("invalid capture")
            reply = (type(capture["status"]) is int and capture["status"] == 200
                     and check_reply(capture["body"], challenge))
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
