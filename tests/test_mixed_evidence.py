"""Operator evidence contracts with synthetic records only."""

import json

import pytest

from szl_inference_gateway.ollama_catalog import PLACEMENT, CLOUD
from szl_inference_gateway.mixed_evidence import (
    compare_catalog, issue, main, snapshot, validate_reply, verify,
)

MODELS = list(PLACEMENT)
PINS = {m: f"{i:064x}" for i, m in enumerate(MODELS, 1)}
CLOUD_MODELS = [m for m, e in PLACEMENT.items() if e == CLOUD and m.endswith(":cloud")]

NOW = 1_900_000_000


def _body():
    return {"object": "list", "data": [
        {"id": m, "digest": PINS[m], "created": i, "object": "model"}
        for i, m in enumerate(MODELS)
    ]}


def _reply(name, nonce):
    return {
        "object": "chat.completion",
        "model": name,
        "choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": nonce},
        }],
    }


def _run():
    plan = issue(PINS, _body(), NOW)
    replies = {name: {"status": 200, "body": _reply(name, nonce)}
               for name, nonce in plan["challenges"].items()}
    return plan, _body(), replies


def test_snapshot_valid():
    assert snapshot(_body(), PINS) == {m: i for i, m in enumerate(MODELS)}


def test_snapshot_duplicates():
    body = _body()
    body["data"][-1] = body["data"][0]
    with pytest.raises(ValueError):
        snapshot(body, PINS)


def test_snapshot_swapped_digest():
    body = _body()
    a, b = body["data"][:2]
    a["digest"], b["digest"] = b["digest"], a["digest"]
    with pytest.raises(ValueError):
        snapshot(body, PINS)


@pytest.mark.parametrize("bad", [None, "x", 1, [1], {"object": "list", "data": "x"}])
def test_snapshot_malformed_types(bad):
    with pytest.raises(ValueError):
        snapshot(bad, PINS)


def test_snapshot_rejects_invalid_dates_and_pins():
    body = _body()
    body["data"][0]["created"] = True
    with pytest.raises(ValueError):
        snapshot(body, PINS)
    bad = {**PINS, MODELS[0]: "0" * 64}
    body = _body()
    body["data"][0]["digest"] = bad[MODELS[0]]
    with pytest.raises(ValueError):
        snapshot(body, bad)


@pytest.mark.parametrize("name", MODELS)
def test_validate_reply_valid(name):
    assert validate_reply(_reply(name, "nonce"), name, "nonce") is None


@pytest.mark.parametrize("name", CLOUD_MODELS)
def test_validate_reply_cloud_suffix_omitted(name):
    body = _reply(name.removesuffix(":cloud"), "nonce")
    assert validate_reply(body, name, "nonce") is None


@pytest.mark.parametrize("change", [
    {"model": "other"}, {"choices": []}, {"error": None}, {"object": "chat.completion.chunk"},
])
def test_validate_reply_wrong_model_or_missing_choice(change):
    name = CLOUD_MODELS[0]
    with pytest.raises(ValueError):
        validate_reply({**_reply(name, "nonce"), **change}, name, "nonce")


@pytest.mark.parametrize("change", [
    {"tool_calls": []}, {"function_call": {}}, {"refusal": "no"}, {"content": " nonce "},
    {"content": "wrong"}, {"content": None}, {"role": "tool"},
])
def test_validate_reply_message(change):
    name = CLOUD_MODELS[0]
    body = _reply(name, "nonce")
    body["choices"][0]["message"].update(change)
    with pytest.raises(ValueError):
        validate_reply(body, name, "nonce")


@pytest.mark.parametrize("change", [{"finish_reason": "length"}, {"index": False}, {"index": 0.0}])
def test_validate_reply_truncated_or_invalid_index(change):
    name = CLOUD_MODELS[0]
    body = _reply(name, "nonce")
    body["choices"][0].update(change)
    with pytest.raises(ValueError):
        validate_reply(body, name, "nonce")


def test_complete_run_allows_reordering_and_no_cross_run_reuse():
    plan, after, replies = _run()
    after["data"].reverse()
    verify(PINS, plan, after, replies, NOW + 1799)
    with pytest.raises(ValueError):
        verify(PINS, issue(PINS, after, NOW), after, replies, NOW)
    with pytest.raises(ValueError):
        validate_reply(_reply(MODELS[0], ""), MODELS[0], "")


@pytest.mark.parametrize("now", [NOW - 1, NOW + 1800, True])
def test_another_time_window(now):
    with pytest.raises(ValueError):
        verify(PINS, *_run(), now)


@pytest.mark.parametrize("field", ["created", "digest"])
def test_drift_after_last_request(field):
    plan, after, replies = _run()
    after["data"][-1][field] = 77 if field == "created" else "f" * 64
    with pytest.raises(ValueError):
        verify(PINS, plan, after, replies, NOW)


@pytest.mark.parametrize("change", [
    {"status": 200.0}, {"status": 402}, {"status": 503}, {"body": None}, {"extra": 1},
])
def test_failure_in_one_row_rejects_all(change):
    plan, after, replies = _run()
    replies[MODELS[5]].update(change)
    with pytest.raises(ValueError):
        verify(PINS, plan, after, replies, NOW)


def test_exact_response_coverage_and_unique_challenges():
    plan, after, replies = _run()
    missing = replies.pop(MODELS[-1])
    with pytest.raises(ValueError):
        verify(PINS, plan, after, replies, NOW)
    replies["alias"] = missing
    with pytest.raises(ValueError):
        verify(PINS, plan, after, replies, NOW)
    replies[MODELS[-1]] = replies.pop("alias")
    nonce = plan["challenges"][MODELS[0]]
    plan["challenges"][MODELS[-1]] = nonce
    missing["body"] = _reply(MODELS[-1], nonce)
    with pytest.raises(ValueError):
        verify(PINS, plan, after, replies, NOW)


def test_catalog_difference_never_aliases_or_echoes_retired_ids():
    assert compare_catalog(_body())["exact"] is True
    body = _body()
    body["data"][0]["id"] = "another-model"
    assert compare_catalog(body) == {
        "advertised_count": 8, "matched": 7, "retirements": 1,
        "missing": [MODELS[0]], "exact": False,
    }


@pytest.mark.parametrize("value", [None, [], "x\n", "x y", "", "a" * 161, "caf\u00e9", MODELS[1]])
def test_ambiguous_public_id(value):
    body = _body()
    body["data"][0]["id"] = value
    with pytest.raises(ValueError):
        compare_catalog(body)


def test_cli_private_plan_consistency_only(tmp_path, capsys):
    def write(key, data):
        path = tmp_path / key
        path.write_text(json.dumps(data), encoding="utf-8")
        return str(path)

    pins = write("pins", PINS)
    catalog = write("catalog", _body())
    assert main(["issue", "--pins", pins, "--before", catalog]) == 0
    plan = json.loads(capsys.readouterr().out)
    replies = {m: {"status": 200, "body": _reply(m, c)} for m, c in plan["challenges"].items()}
    args = ["check", "--pins", pins, "--plan", write("plan", plan),
            "--replies", write("replies", replies), "--after", catalog]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out) == {
        "scope": "check", "result": "EVIDENCE_CONSISTENT", "models": 8,
        "payment_verified": False, "production_authorized": False,
    }
    for raw in [b'{"data":[], "data":["private"]}', b"private" * 160000, b'{"x":NaN}']:
        (tmp_path / "replies").write_bytes(raw)
        assert main(args) == 2
        result = capsys.readouterr().out
        assert "private" not in result
        assert json.loads(result)["result"] == "INVALID_EVIDENCE"
