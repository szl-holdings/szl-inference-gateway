"""Synthetic Unity streams. No live requests, credentials or payment data."""
import json

import pytest

from szl_inference_gateway.unity_compat import (
    CLOUD, KIMI, SUPER, _same_super_engine, check_stream, main,
)

EXPECTED = "unique-stream-415723"
REMOTE = SUPER.removesuffix(":cloud")


def frames():
    def chunk(delta, finish=None):
        return {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "created": 100,
                "model": SUPER, "szl": {"engine": REMOTE},
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    usage = chunk({})
    usage.update(choices=[], usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})
    return [chunk({"role": "assistant"}), chunk({"content": EXPECTED[:4]}),
            chunk({"content": EXPECTED[4:]}), chunk({}, "stop"), usage]


def capture(rows):
    body = "".join("data: " + json.dumps(r) + "\n\n" for r in rows) + "data: [DONE]\n\n"
    return {"status": 200, "content_type": "text/event-stream", "body": body}


@pytest.mark.parametrize("values,expected", [
    ([SUPER, SUPER], True), ([REMOTE, REMOTE], True), ([SUPER, REMOTE], False),
    ({"label": SUPER}, False), ([], False), (SUPER, False), ([SUPER, 1], False),
    ([SUPER, {"name": SUPER}], False), ([None], False), (["nemotron-local"], False),
])
def test_single_engine(values, expected):
    assert _same_super_engine(values) is expected


def test_raw_unity_stream():
    for engine in (SUPER, REMOTE):
        rows = frames()
        for row in rows:
            row["szl"]["engine"] = engine
        doc = capture(rows)
        assert check_stream(doc, EXPECTED)
        assert not check_stream(doc, EXPECTED + "x")
        doc["body"] = doc["body"].replace("\n", "\r\n")
        doc["content_type"] += "; charset=utf-8"
        assert check_stream(doc, EXPECTED)


@pytest.mark.parametrize("i", range(5))
@pytest.mark.parametrize("change", [
    {"szl": {}}, {"szl": {"engine": SUPER}}, {"szl": {"engine": "nemotron-3-nano:4b"}},
    {"szl": {"engine": REMOTE, "error": None}}, {"model": KIMI}, {"created": True},
    {"error": "provider failed"}, {"id": "second-call"}, {"choices": "bad"},
])
def test_rejects_any_inconsistent_event(i, change):
    rows = frames()
    rows[i].update(change)
    assert not check_stream(capture(rows), EXPECTED)


@pytest.mark.parametrize("i", range(5))
def test_incomplete_or_repeated(i):
    rows = frames()
    assert not check_stream(capture(rows[:i] + rows[i + 1:]), EXPECTED)
    assert not check_stream(capture(rows[:i] + [rows[i]] + rows[i:]), EXPECTED)


def test_terminal_and_framing():
    doc = capture(frames())
    raw = doc["body"]
    for bad in (raw[:-1], raw[:-14], raw + "data: [DONE]\n\n", raw + "x",
                raw.replace('"id":', '"id": "other", "id":', 1),
                raw.replace('"stop"', '"length"'), raw.replace('"assistant"', '"user"'),
                raw.replace('"total_tokens": 5', '"total_tokens": 6'),
                raw.replace('"index": 0', '"index": false'), raw.replace("data: ", "event: ")):
        assert not check_stream({**doc, "body": bad}, EXPECTED)
    for change in ({"status": 402}, {"status": 200.0}, {"content_type": "application/json"},
                   {"body": None}, {"content": "alternate"}):
        assert not check_stream({**doc, **change}, EXPECTED)


def test_stream_cli(tmp_path, capsys):
    def put(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return str(path)

    def registry(*ids):
        return {"object": "list", "data": [
            {"id": i, "owned_by": CLOUD, "object": "model"} for i in ids]}

    args = ["--before", put("old", registry(KIMI)), "--candidate", put("new", registry(KIMI, SUPER)),
            "--stream", put("stream", capture(frames()))]
    assert main(args) == 2
    capsys.readouterr()
    args += ["--challenge", put("challenge", EXPECTED)]
    for expected, status in (("RESPONSE_CONSISTENT", 0), ("RESPONSE_MISMATCH", 2),
                             ("CATALOG_MISMATCH", 2)):
        if expected == "RESPONSE_MISMATCH":
            rows = frames()
            del rows[-1]["szl"]
            put("stream", capture(rows))
        if expected == "CATALOG_MISMATCH":
            put("new", registry(KIMI))
            put("stream", capture(frames()))
        assert main(args) == status
        raw = capsys.readouterr().out
        assert EXPECTED not in raw and "chatcmpl-demo" not in raw
        result = json.loads(raw)
        assert result["scope"] == "unity_stream" and result["result"] == expected
        assert not any(result[k] for k in (
            "production_authorized", "placement_verified", "payment_verified"))
