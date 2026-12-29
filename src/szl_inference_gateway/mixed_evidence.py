"""Check private mixed-profile evidence offline. No network, signing or payment."""

from __future__ import annotations

import argparse
import json
import re
import secrets
import time
from pathlib import Path

from .ollama_catalog import CLOUD, PLACEMENT, OllamaCatalog, _object
from .origin_allowlist import OriginConfigError


def snapshot(body: object, pins: dict[str, str]) -> dict[str, int]:
    if not isinstance(body, dict) or body.get("object") != "list" or "error" in body:
        raise ValueError("E_BODY")
    data = body.get("data")
    if not isinstance(data, list):
        raise ValueError("E_DATA")
    try:
        OllamaCatalog(pins)  # Reuse the exact eight mixed-profile pins policy.
    except OriginConfigError:
        raise ValueError("E_PINS") from None
    rows = {}
    for row in data:
        if not isinstance(row, dict) or row.get("object") != "model":
            raise ValueError("E_ROW")
        model_id = row.get("id")
        if not isinstance(model_id, str) or model_id not in pins:
            raise ValueError("E_ID")
        if model_id in rows:
            raise ValueError("E_DUP")
        if row.get("digest") != pins[model_id]:
            raise ValueError("E_DIGEST")
        created = row.get("created")
        if type(created) is not int or created < 0:
            raise ValueError("E_CREATED")
        rows[model_id] = created
    if rows.keys() != pins.keys():
        raise ValueError("E_SET")
    return rows


def validate_reply(body: object, model: str, challenge: str) -> None:
    if not isinstance(model, str) or model not in PLACEMENT:
        raise ValueError("E_MODEL")
    if not isinstance(challenge, str) or not challenge.strip() or not isinstance(body, dict):
        raise ValueError("E_BODY")
    if body.get("object") != "chat.completion" or "error" in body:
        raise ValueError("E_BODY")
    actual = body.get("model")
    if actual != model:
        if PLACEMENT[model] != CLOUD or actual != model.removesuffix(":cloud"):
            raise ValueError("E_MODEL")
    choices = body.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ValueError("E_CHOICES")
    choice = choices[0]
    if not isinstance(choice, dict) or "error" in choice:
        raise ValueError("E_CHOICE")
    if type(choice.get("index")) is not int or choice["index"] != 0:
        raise ValueError("E_INDEX")
    if choice.get("finish_reason") != "stop":
        raise ValueError("E_FINISH")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant" or "error" in message:
        raise ValueError("E_MESSAGE")
    if message.get("content") != challenge:
        raise ValueError("E_CONTENT")
    for field in ("tool_calls", "function_call", "refusal"):
        if field in message and message[field] is not None:
            raise ValueError("E_FIELD")


def compare_catalog(body: object) -> dict:
    if not isinstance(body, dict) or body.get("object") != "list" or "error" in body:
        raise ValueError("invalid_catalog")
    data = body.get("data")
    if not isinstance(data, list) or not data or len(data) > 256:
        raise ValueError("invalid_catalog")
    names = []
    for row in data:
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError("invalid_catalog")
        name = row["id"]
        if not isinstance(name, str) or not name or len(name) > 160:
            raise ValueError("invalid_catalog")
        if not name.isascii() or not name.isprintable() or " " in name:
            raise ValueError("invalid_catalog")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("invalid_catalog")
    required = set(PLACEMENT)
    advertised = set(names)
    matched = len(required & advertised)
    missing = sorted(required - advertised)
    retirements = len(advertised - required)
    return {
        "advertised_count": len(names),
        "matched": matched,
        "missing": missing,
        "retirements": retirements,
        "exact": advertised == required,
    }


def issue(pins: dict, before: dict, now: int) -> dict:
    """Retain the validated catalog fields independently of the reply bundle."""
    if type(now) is not int or now < 0:
        raise ValueError("time")
    created = snapshot(before, pins)
    return {
        "schema": "mixed-plan/v1",
        "issued": now,
        "before": {"object": "list", "data": [
            {"object": "model", "id": name, "digest": pins[name], "created": created[name]}
            for name in pins
        ]},
        "challenges": {model: secrets.token_hex(16) for model in pins},
    }


def verify(pins: dict, plan: dict, after: dict, replies: dict, now: int) -> None:
    """Check consistency only. The operator controls plan integrity and capture."""
    if type(now) is not int or now < 0:
        raise ValueError("time")
    if not isinstance(plan, dict) or set(plan) != {"schema", "issued", "before", "challenges"}:
        raise ValueError("plan")
    if plan["schema"] != "mixed-plan/v1":
        raise ValueError("schema")
    issued = plan["issued"]
    if type(issued) is not int or issued < 0 or not issued <= now < issued + 1800:
        raise ValueError("expired")
    if snapshot(plan["before"], pins) != snapshot(after, pins):
        raise ValueError("changed")
    challenges = plan["challenges"]
    if not isinstance(challenges, dict) or challenges.keys() != pins.keys():
        raise ValueError("models")
    values = list(challenges.values())
    if any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{32}", v) for v in values):
        raise ValueError("challenge")
    if len(set(values)) != len(values):
        raise ValueError("duplicate_challenge")
    if not isinstance(replies, dict) or replies.keys() != pins.keys():
        raise ValueError("replies")
    for model in pins:
        reply = replies[model]
        if not isinstance(reply, dict) or set(reply) != {"status", "body"}:
            raise ValueError("reply")
        status = reply["status"]
        if type(status) is not int or status != 200:
            raise ValueError("status")
        validate_reply(reply["body"], model, challenges[model])


def _read(path: str, limit: int = 1_048_576) -> dict:
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("E_SIZE")
    return _object(raw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    compare = commands.add_parser("compare", help="Check public ID compatibility only")
    compare.add_argument("--catalog", required=True)
    prepare = commands.add_parser("issue", help="Print a private, short-lived plan")
    prepare.add_argument("--pins", required=True)
    prepare.add_argument("--before", required=True)
    check = commands.add_parser("check", help="Check eight completed offline responses")
    for flag in ("pins", "plan", "after", "replies"):
        check.add_argument("--" + flag, required=True)
    args = parser.parse_args(argv)
    report = {"scope": args.action, "payment_verified": False, "production_authorized": False}
    try:
        if args.action == "compare":
            result = compare_catalog(_read(args.catalog))
            print(json.dumps({**report, **result}, sort_keys=True))
            return 0 if result["exact"] else 2
        pins = _read(args.pins, 8192)
        if args.action == "issue":
            plan = issue(pins, _read(args.before), int(time.time()))
            print(json.dumps(plan, sort_keys=True))
            return 0
        verify(pins, _read(args.plan), _read(args.after), _read(args.replies), int(time.time()))
    except (ValueError, OSError, RecursionError):
        # Do not print filenames, provider bodies, challenges or input data on errors.
        print(json.dumps({**report, "result": "INVALID_EVIDENCE"}, sort_keys=True))
        return 2
    print(json.dumps({**report, "result": "EVIDENCE_CONSISTENT", "models": len(pins)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
