"""Replay compact inputs and unambiguous field relocation without live models."""

from copy import deepcopy

import pytest
from dynamic_graph import FakeModelClient, ModelCallError, ModelRequest
from pydantic import BaseModel, ConfigDict, ValidationError

from karen import IntentRecognizer
from karen.intent.recognizer import Assessment
from karen.intent.wire import compact_repeated_text, expand_repeated_text, relocate_extra_field

LONG_TEXT = "一段完整证据。Unicode 🔍 与引号“原文”\n" * 180


def model_request(data):
    return ModelRequest(
        role="intent", system_instruction="System", task_instruction="Task",
        input_data=data, output_schema=Assessment.model_json_schema(), timeout_seconds=6,
    )


def draft():
    return {
        "decision": {
            "outcome": "ready",
            "goal": {
                "objective": "给客户准备进度草稿",
                "success_criteria": ["说明当前进展"],
                "constraints": ["仅草稿，不能发送"],
            },
        },
    }


def extra_draft():
    d = draft()
    d["decision"]["evidence_coverage"] = [
        {"evidence_id": "e1", "disposition": "covered", "reason": "符合要求", "output_quote": "说明当前进展"},
    ]
    fixed = deepcopy(d)
    fixed["decision"]["goal"]["evidence_coverage"] = fixed["decision"].pop("evidence_coverage")
    return d, fixed


def test_exact_storage_dedup_roundtrip_and_collision_refusal():
    value = {
        "memory": {"source": {"quote": LONG_TEXT, "pointer": "/text"}},
        "messages": [{"role": "user", "content": LONG_TEXT}],
        "near_match": LONG_TEXT + "末尾不可省略",
    }
    packed, before, after = compact_repeated_text(value, instruction_bytes=100)
    assert expand_repeated_text(packed) == value
    assert before - after > 2000
    assert compact_repeated_text({"unique": LONG_TEXT}) is None
    assert compact_repeated_text({**value, "original": {"$karen_text_ref": "1"}}) is None


@pytest.mark.parametrize("mode", [None, "shadow", "on", "off"])
async def test_intent_applies_wire_only_in_on_mode(monkeypatch, mode):
    monkeypatch.delenv("KAREN_INTENT_SHARED_TEXT", raising=False)
    if mode is not None:
        monkeypatch.setenv("KAREN_INTENT_SHARED_TEXT", mode)
    data = {"messages": [LONG_TEXT], "memory": {"details": [LONG_TEXT]}}
    model = FakeModelClient([draft()])
    result = await IntentRecognizer(model)._validated(model_request(data), Assessment)
    assert result.model_dump() == Assessment.model_validate(draft()).model_dump()
    first, = model.requests
    if mode in {None, "on"}:
        assert expand_repeated_text(first.input_data) == data
    else:
        assert first.input_data == data


async def test_structural_repair_falls_back_to_full_unpacked_input(monkeypatch):
    monkeypatch.setenv("KAREN_INTENT_SHARED_TEXT", "on")
    monkeypatch.setenv("KAREN_INTENT_SCHEMA_RELOCATION", "1")
    error = ModelCallError("MODEL_RESPONSE_INVALID", "invalid provider response", raw_response="{}")
    data = {"messages": [LONG_TEXT], "memory": {"details": [LONG_TEXT]}}
    model = FakeModelClient([error, draft()])
    await IntentRecognizer(model)._validated(model_request(data), Assessment)
    first, repair = model.requests
    assert expand_repeated_text(first.input_data) == data
    assert repair.input_data["original_input"] == data
    assert "$karen_shared_text" not in repair.input_data
    assert repair.timeout_seconds <= first.timeout_seconds


@pytest.mark.parametrize("enabled", [None, False, True])
async def test_replay_misplaced_field_produces_same_valid_goal_in_one_call(monkeypatch, enabled):
    if enabled is None:
        monkeypatch.delenv("KAREN_INTENT_SCHEMA_RELOCATION", raising=False)
    else:
        monkeypatch.setenv("KAREN_INTENT_SCHEMA_RELOCATION", "1" if enabled else "0")
    before, fixed = extra_draft()
    original = deepcopy(before)
    model = FakeModelClient([before, fixed])
    seen = []

    def validate(result):
        seen.append(result)
        assert result.decision.goal.evidence_coverage[0].output_quote == "说明当前进展"

    result = await IntentRecognizer(model)._validated(model_request({}), Assessment, validate=validate)
    assert result.model_dump() == Assessment.model_validate(fixed).model_dump()
    assert seen == [result] and before == original
    assert len(model.requests) == (2 if enabled is False else 1)


async def test_relocation_preserves_business_validation_and_full_repair(monkeypatch):
    monkeypatch.setenv("KAREN_INTENT_SCHEMA_RELOCATION", "1")
    before, fixed = extra_draft()
    fixed["decision"]["goal"]["evidence_coverage"] = []
    model = FakeModelClient([before, fixed])

    def validate(result):
        if result.decision.goal.evidence_coverage:
            raise ValueError("unsupported_evidence")

    result = await IntentRecognizer(model)._validated(model_request({"origin": LONG_TEXT}), Assessment, validate=validate)
    assert len(model.requests) == 2 and not result.decision.goal.evidence_coverage
    assert model.requests[-1].input_data["original_input"] == {"origin": LONG_TEXT}


def test_relocation_cannot_guess_between_children_or_overwrite():
    class Child(BaseModel):
        model_config = ConfigDict(extra="forbid")
        evidence: str | None = None


    for existing, two_children in [(True, False), (False, True)]:
        # Test output schema inferred from the contract rather than hard-coded fields.
        class Inner(BaseModel):
            model_config = ConfigDict(extra="forbid")
            first: Child
            second: Child | None = None

        class Outer(BaseModel):
            model_config = ConfigDict(extra="forbid")
            inner: Inner

        data = {"inner": {"evidence": "must not overwrite", "first": {"evidence": "original"} if existing else {}}}
        if two_children:
            data["inner"]["second"] = {}
        original = deepcopy(data)
        with pytest.raises(ValidationError) as exc:
            Outer.model_validate(data)
        errors = [{"path": list(e["loc"]), "type": e["type"]} for e in exc.value.errors()]
        assert relocate_extra_field(data, errors, Outer.model_json_schema()) is None
        assert data == original


async def test_transport_marker_cannot_leak_into_goal(monkeypatch):
    monkeypatch.delenv("KAREN_INTENT_SHARED_TEXT", raising=False)
    data = {"messages": [LONG_TEXT], "memory": {"details": [LONG_TEXT]}}
    leaked = draft()
    leaked["decision"]["goal"]["objective"] = '内容见 {"$karen_text_ref": "1"}'
    model = FakeModelClient([leaked, draft()])
    result = await IntentRecognizer(model)._validated(model_request(data), Assessment)
    assert result.model_dump() == Assessment.model_validate(draft()).model_dump()
    assert len(model.requests) == 2
    assert model.requests[1].input_data["original_input"] == data
