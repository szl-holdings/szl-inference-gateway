"""Synthetic Unity captures. Never contact an origin or submit a payment."""
import json

import pytest

from szl_inference_gateway.unity_compat import CLOUD, KIMI, SUPER, check_reply, compare, main

CHALLENGE = "fixture-unique-challenge"
IDS = {"A": KIMI, "B": "preserve-existing", "S": SUPER, "X": "unexpected"}


def catalog(codes):
    return {"object": "list", "data": [
        {"object": "model", "id": IDS[letter.upper()],
         "owned_by": "different" if letter.islower() else CLOUD}
        for letter in codes
    ]}


def reply():
    return {"model": SUPER, "object": "chat.completion", "szl": {"engine": SUPER},
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": CHALLENGE}}]}


@pytest.mark.parametrize("codes,ok,removed,changed,extra", [
    ("ABS", True, 0, 0, 0),
    ("AB", False, 0, 0, 0),
    ("AS", False, 1, 0, 0),
    ("B", False, 1, 0, 0),
    ("aBS", False, 0, 1, 0),
    ("AbS", False, 0, 1, 0),
    ("ABs", False, 0, 0, 0),
    ("ABSX", False, 0, 0, 1),
    ("aXs", False, 1, 1, 1),
    ("SBA", True, 0, 0, 0),
])
def test_update(codes, ok, removed, changed, extra):
    result = compare(catalog("AB"), catalog(codes))
    assert result["compatible"] is ok
    assert (result["removed"], result["changed"], result["unexpected"]) == (removed, changed, extra)


def routed():
    doc = catalog("ABS")
    doc["data"][1].update(owned_by="szl-blackwell-gpu", engine="host", route="lane",
                          noca_upstream_model="worker")
    return doc


@pytest.mark.parametrize("field", ["route", "noca_upstream_model", "engine"])
def test_route_identity(field):
    old, new = routed(), routed()
    old["data"].pop()  # add Super while retaining the existing Blackwell mapping
    assert compare(old, new)["compatible"]
    new["data"][1][field] = "replacement"
    result = compare(old, new)
    assert not result["compatible"] and result["changed"] == 1


def test_losing_or_adding_route_metadata_is_a_change():
    old, new = routed(), routed()
    for field in ("route", "noca_upstream_model"):
        del new["data"][1][field]
    for left, right in ((old, new), (new, old)):
        result = compare(left, right)
        assert not result["compatible"] and result["changed"] == 1


@pytest.mark.parametrize("field", ["route", "noca_upstream_model", "engine"])
def test_rejects_incomplete_route_and_invalid_values(field):
    for value in (None, "", " ", 1, [], {}):
        doc = routed()
        doc["data"][1][field] = value
        with pytest.raises(ValueError):
            compare(routed(), doc)
    doc = routed()
    del doc["data"][1][field]
    with pytest.raises(ValueError):
        compare(doc, routed())


@pytest.mark.parametrize("index", [0, 1, 2])
def test_cloud_cannot_claim_blackwell_routing(index):
    doc = catalog("ABS")
    doc["data"][index].update(route="lane", noca_upstream_model="worker", engine="host")
    with pytest.raises(ValueError):
        compare(doc, doc)


def test_preserves_engines_and_idempotence():
    old = catalog("ABS")
    old["data"][1]["engine"] = "local"
    assert compare(old, old)["compatible"]
    assert compare(old, catalog("ABS"))["changed"] == 1
    assert not compare(catalog("B"), catalog("BS"))["compatible"]
    candidate = catalog("ABS")
    candidate["data"][2]["engine"] = "nemotron-3-nano:4b"
    assert not compare(catalog("AB"), candidate)["compatible"]
    candidate["data"][2]["id"] = SUPER.upper()
    assert not compare(catalog("AB"), candidate)["compatible"]


@pytest.mark.parametrize("bad", [None, [], "text", catalog(""), catalog("AAS"),
                                  {**catalog("ABS"), "error": None}, catalog("A" * 257)])
def test_unusable_captures(bad):
    for pair in [(bad, catalog("ABS")), (catalog("AB"), bad)]:
        with pytest.raises(ValueError):
            compare(*pair)


@pytest.mark.parametrize("change", [
    {"id": " fake"}, {"engine": None}, {"object": "other"}, {"owned_by": ""},
    {"error": None}, {"id": "bad\n"}, {"id": 1}, {"id": "mоdel"},
])
def test_invalid_row(change):
    doc = catalog("ABS")
    doc["data"][-1].update(change)
    with pytest.raises(ValueError):
        compare(catalog("AB"), doc)


def test_cannot_use_request_label_as_proof_of_engine():
    body = reply()
    for engine in (SUPER, SUPER.removesuffix(":cloud")):
        body["szl"]["engine"] = engine
        assert check_reply(body, CHALLENGE)
    for engine in ("nemotron-local", "nemotron-3-nano:4b", KIMI, None, " " + SUPER):
        body["szl"]["engine"] = engine
        assert not check_reply(body, CHALLENGE)
    assert not check_reply(reply(), CHALLENGE + "-other")
    assert not check_reply({**reply(), "model": KIMI}, CHALLENGE)
    assert not check_reply({**reply(), "choices": []}, CHALLENGE)
    assert not check_reply({**reply(), "response": CHALLENGE}, CHALLENGE)
    for change in [{"finish_reason": "length"}, {"index": False}, {"text": CHALLENGE}]:
        body = reply()
        body["choices"][0].update(change)
        assert not check_reply(body, CHALLENGE)


@pytest.mark.parametrize("field", ["error", "errors", "tool_calls", "function_call", "delta", "refusal"])
def test_conflicting_replies(field):
    for level in range(4):
        body = reply()
        choice = body["choices"][0]
        (body, body["szl"], choice, choice["message"])[level][field] = None
        assert not check_reply(body, CHALLENGE)


def test_cli_keeps_raw_evidence_private(tmp_path, capsys):
    def put(name, obj):
        path = tmp_path / name
        path.write_text(json.dumps(obj))
        return str(path)

    def run(args, code, label):
        assert main(args) == code
        raw = capsys.readouterr().out
        assert CHALLENGE not in raw and "preserve-existing" not in raw
        result = json.loads(raw)
        assert result["result"] == label
        assert not any(result[k] for k in (
            "production_authorized", "payment_verified", "placement_verified"))

    args = ["--before", put("old", catalog("AB")), "--candidate", put("new", catalog("ABS"))]
    run(args, 2, "CATALOG_ONLY")
    args += ["--reply", put("answer", {"status": 200, "body": reply()})]
    run(args, 2, "INVALID_EVIDENCE")
    args += ["--challenge", put("expected", CHALLENGE)]
    run(args, 0, "RESPONSE_CONSISTENT")
    for status in (402, 200.0, True, None):
        put("answer", {"status": status, "body": reply()})
        run(args, 2, "RESPONSE_MISMATCH")
    put("answer", {"status": 200, "body": {**reply(), "szl": {"engine": "nemotron-3-nano:4b"}}})
    run(args, 2, "RESPONSE_MISMATCH")
    put("new", catalog("AS"))
    run(args, 2, "CATALOG_MISMATCH")
    for raw in [b'{"data":[],"data":[]}', b"x" * 262145, b"NaN", b"\xff"]:
        (tmp_path / "new").write_bytes(raw)
        run(args, 2, "INVALID_EVIDENCE")
