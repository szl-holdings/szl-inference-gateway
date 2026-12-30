"""Synthetic Unity streams. No live requests, credentials or payment data."""
import json

import pytest

from szl_inference_gateway.unity_compat import (
    CLOUD, KIMI, SUPER, _same_engine, check_pair, check_stream, main,
)

EXPECTED = "unique-stream-415723"
REMOTE = SUPER.removesuffix(":cloud")


def frames(model=SUPER, text=EXPECTED, request_id="chatcmpl-demo"):
    def chunk(delta, finish=None):
        return {"id": request_id, "object": "chat.completion.chunk", "created": 100,
                "model": model, "szl": {"engine": model.removesuffix(":cloud")},
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    usage = chunk({})
    usage.update(choices=[], usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5})
    return [chunk({"role": "assistant"}), chunk({"content": text[:4]}),
            chunk({"content": text[4:]}), chunk({}, "stop"), usage]


def capture(rows):
    body = "".join("data: " + json.dumps(r) + "\n\n" for r in rows) + "data: [DONE]\n\n"
    return {"status": 200, "content_type": "text/event-stream", "body": body}


@pytest.mark.parametrize("values,expected", [
    ([SUPER, SUPER], True), ([REMOTE, REMOTE], True), ([SUPER, REMOTE], False),
    ({"label": SUPER}, False), ([], False), (SUPER, False), ([SUPER, 1], False),
    ([SUPER, {"name": SUPER}], False), ([None], False), (["nemotron-local"], False),
])
def test_single_engine(values, expected):
    assert _same_engine(values, SUPER) is expected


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


CHALLENGES = {KIMI: "fresh-for-kimi-14182", SUPER: EXPECTED}


def pair(*streaming):
    result = {}
    for model, challenge in CHALLENGES.items():
        request_id = "chatcmpl-" + model.split("-")[0]
        if model in streaming:
            result[model] = capture(frames(model, challenge, request_id))
        else:
            body = {"id": request_id, "object": "chat.completion", "model": model,
                    "szl": {"engine": model}, "choices": [
                        {"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": challenge}}]}
            result[model] = {"status": 200, "body": body}
    return result


@pytest.mark.parametrize("streams", [(), (KIMI,), (SUPER,), (KIMI, SUPER)])
def test_independent_captures(streams):
    replies = pair(*streams)
    assert check_pair(replies, CHALLENGES)
    assert not check_pair({KIMI: replies[SUPER], SUPER: replies[KIMI]}, CHALLENGES)
    assert not check_pair(replies, {**CHALLENGES, SUPER: "stale-response-58237"})
    assert not check_pair(replies, {KIMI: EXPECTED, SUPER: CHALLENGES[KIMI]})
    replay = json.dumps(replies).replace("chatcmpl-kimi", "chatcmpl-nemotron")
    assert not check_pair(json.loads(replay), CHALLENGES)
    duplicate = json.dumps(replies).replace(CHALLENGES[KIMI][:4], EXPECTED[:4])
    duplicate = duplicate.replace(CHALLENGES[KIMI][4:], EXPECTED[4:])
    assert not check_pair(json.loads(duplicate), dict.fromkeys(CHALLENGES, EXPECTED))


@pytest.mark.parametrize("bad", [None, [], {}, {KIMI: EXPECTED}, {**CHALLENGES, "other": "extra"}])
def test_require_exact_pair(bad):
    assert not check_pair(bad, CHALLENGES)
    assert not check_pair(pair(), bad)


@pytest.mark.parametrize("model", [KIMI, SUPER])
@pytest.mark.parametrize("bad", [
    {"id": None}, {"id": " bad"}, {"model": "different"}, {"szl": {"engine": "nano"}},
    {"engine": "fallback"}, {"owned_by": "local"}, {"fallback": True}, {"error": "failed"},
])
def test_bad_regular_member(model, bad):
    replies = pair()
    replies[model]["body"].update(bad)
    assert not check_pair(replies, CHALLENGES)


@pytest.mark.parametrize("field", ["message", "choice"])
@pytest.mark.parametrize("bad", [{"fallback": True}, {"engine": "other"}, {"szl": {"engine": SUPER}}])
def test_nested_contradiction(field, bad):
    replies = pair()
    choice = replies[KIMI]["body"]["choices"][0]
    target = choice if field == "choice" else choice["message"]
    target.update(bad)
    assert not check_pair(replies, CHALLENGES)


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("bad", [
    {"engine": KIMI}, {"engine": REMOTE}, {"owned_by": "local"}, {"fallback": True},
])
def test_bad_kimi_event(index, bad):
    rows = frames(KIMI, CHALLENGES[KIMI])
    rows[index]["szl"].update(bad)
    assert not check_pair({**pair(), KIMI: capture(rows)}, CHALLENGES)


@pytest.mark.parametrize("key", ["fallback_model", "fallback_engine", "route", "noca_upstream_model"])
@pytest.mark.parametrize("stream", [False, True])
def test_reject_conflicting_route_metadata(key, stream):
    replies = pair()
    if stream:
        rows = frames(KIMI, CHALLENGES[KIMI])
        rows[-1]["szl"][key] = "other"
        replies[KIMI] = capture(rows)
    else:
        replies[KIMI]["body"]["szl"][key] = "other"
    assert not check_pair(replies, CHALLENGES)


@pytest.mark.parametrize("flag, valid", [(False, True), (True, False), (0, False), ("false", False), (None, False)])
def test_serve_fallback_used_must_be_boolean_false(flag, valid):
    replies = pair()
    replies[KIMI]["body"]["szl"]["fallback_used"] = flag
    assert check_pair(replies, CHALLENGES) is valid
    rows = frames()
    rows[-1]["szl"]["fallback_used"] = flag
    assert check_pair({**pair(), SUPER: capture(rows)}, CHALLENGES) is valid


def test_cli_pair(tmp_path, capsys):
    def put(name, doc):
        path = tmp_path / name
        path.write_text(json.dumps(doc))
        return str(path)

    def run(code, result):
        assert main(args) == code
        raw = capsys.readouterr().out
        assert all(v not in raw for v in (*CHALLENGES.values(), KIMI, SUPER, "chatcmpl-"))
        doc = json.loads(raw)
        assert doc["result"] == result
        assert not any(doc[k] for k in ("production_authorized", "payment_verified", "placement_verified"))
        assert doc["scope"] == "unity_pair"

    rows = [{"object": "model", "owned_by": CLOUD, "id": key} for key in CHALLENGES]
    args = ["--before", put("old", {"object": "list", "data": rows[:1]}),
            "--candidate", put("new", {"object": "list", "data": rows}),
            "--pair", put("captures", pair(KIMI))]
    run(2, "INVALID_EVIDENCE")
    args += ["--challenge", put("challenges", CHALLENGES)]
    run(0, "RESPONSE_CONSISTENT")
    for invalid in [402, 200.0, True]:
        put("captures", {**pair(), SUPER: {**pair()[SUPER], "status": invalid}})
        run(2, "RESPONSE_MISMATCH")
    partial = pair(KIMI)
    partial[KIMI]["body"] = partial[KIMI]["body"].removesuffix("data: [DONE]\n\n")
    put("captures", partial)
    run(2, "RESPONSE_MISMATCH")
    (tmp_path / "captures").write_text('{"duplicate":1,"duplicate":2}')
    run(2, "INVALID_EVIDENCE")
    put("captures", pair(KIMI))
    rows[1]["owned_by"] = "other"
    put("new", {"object": "list", "data": rows})
    run(2, "CATALOG_MISMATCH")
    with pytest.raises(SystemExit):
        main(args + ["--reply", "other"])
