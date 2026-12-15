import copy

import pytest
from dynamic_graph import (
    DynamicGraphEngine, EngineConfig, ExecutionPolicy, FakeModelClient, GoalSpec, GraphSpec,
    ModelBindings, ModelRequest, ModelResponse,
)
from karen.model.evidence_handoff import (
    SOURCE_GUIDANCE, SOURCE_REF, SOURCE_TABLE, pack_evidence_handoff, restore_evidence_handoff,
)
from karen.model.models import KarenWorkerModel


URL = "https://example.org/synthetic/research/" + "p/" * 120
TITLE = "合成田野记录与证据旁注" * 15


def sample():
    return {
        "branch_a": [{
            "source_url": URL, "source_title": TITLE,
            "quote": "甲：记载是肯定的。" + "同一条原文。" * 30, "caveat": "甲局限",
        }] * 10,
        "branch_b": [{
            "source_url": URL, "source_title": TITLE,
            "supporting_passage": "乙：独立材料反驳甲。" + "乙原文。" * 15,
            "caveat": "必须保留反例", "attribution": "另一档案纸本",
        }, {
            "source_url": URL, "source_title": "同一链接不同标题",
            "supporting_passage": "另一版本。", "caveat": "不要合并版本", "attribution": "别的版本",
        }],
        "question": "研究问题不能删",
        "input_routes": ["保持", "次序"],
    }


def delivery():
    return {"answer": "结论独立表达。",
            "evidence": [{"source": URL, "text": "乙：独立材料反驳甲。"}],
            "limitations": [{"description": "必须保留反例"}]}


def graph_for(goal):
    out = goal.output_schema.document()
    ins = goal.input_schema.document()
    keysets = list(out["properties"])
    fields = {
        key: {"value_schema": out["properties"][key], "update_schema": out["properties"][key],
              "initial": {"literal": "" if key == "answer" else []},
              "reducer": {"name": "builtin.replace", "version": "1.0.0"}}
        for key in keysets
    }
    return GraphSpec.model_validate({
        "dsl_version": "1.0", "state_fields": fields,
        "nodes": [{
            "id": "synth", "kind": "llm", "model_role": "worker", "instruction": "Synthesize",
            "input_schema": ins, "output_schema": out, "depends_on": [],
            "input_bindings": {k: {"source": "input", "pointer": "/" + k} for k in goal.inputs},
            "writes": [{"field": k, "output_pointer": "/" + k} for k in keysets],
        }],
        "outputs": {k: {"source": "state", "field": k, "pointer": ""} for k in keysets},
    })


def test_roundtrip_preserves_conflicts_metadata_versions_and_duplicates():
    raw = sample()
    before = copy.deepcopy(raw)
    out = pack_evidence_handoff(raw)
    assert out is not None
    assert out.bytes_after < out.bytes_before - 512
    restored = restore_evidence_handoff(out.data)
    assert restored == raw == before
    assert list(restored) == list(raw)
    assert len(restored["branch_a"]) == 10
    assert out.data["branch_b"][0][SOURCE_REF] == out.data["branch_a"][0][SOURCE_REF]
    assert SOURCE_REF not in out.data["branch_b"][1]
    assert out.data["branch_b"][0]["caveat"] == "必须保留反例"


@pytest.mark.parametrize("mutate", [
    lambda data: data.update({SOURCE_TABLE: {}}),
    lambda data: data.update(question="Contains KR_SRC_123 literally"),
    lambda data: data.pop("branch_a"),
    lambda data: data.update(branch_a=data["branch_a"][:1], branch_b=data["branch_b"][:1]),
    lambda data: data.update(branch_b=[{"source_url": URL}]),
])
def test_unsafe_ambiguous_or_small_input_remains_unpacked(mutate):
    data = sample()
    mutate(data)
    assert pack_evidence_handoff(data) is None


@pytest.mark.parametrize(("enabled", "max_attempts", "leak", "packed"), [
    (False, 2, False, False), (True, 1, False, False),
    (True, 2, False, True), (True, 2, True, True),
])
async def test_run_graph_uses_only_final_handoff_and_retries_with_original_input(
    tmp_path, enabled, max_attempts, leak, packed,
):
    initial = sample()
    goal = GoalSpec(objective="Review synthetic contradictory evidence", inputs=initial)
    answer = delivery()
    if leak:
        responses = [ModelResponse({**answer, "answer": "引用 KR_SRC_1。"},
                                   usage={"input_tokens": 10, "output_tokens": 5}),
                     ModelResponse(answer, usage={"input_tokens": 15, "output_tokens": 6})]
    else:
        responses = [ModelResponse(answer, usage={"input_tokens": 8, "output_tokens": 2})]
    backend = FakeModelClient(responses)
    fake_planner = FakeModelClient([])
    engine = DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path),
                                models=ModelBindings(fake_planner, KarenWorkerModel(
                                    backend, pack_final_evidence=enabled,
                                )))
    result = await engine.run_graph(goal=goal, graph_spec=graph_for(goal),
                                    policy=ExecutionPolicy(max_node_attempts=max_attempts))
    assert result.execution_status == "COMPLETED", result.diagnostics
    assert result.outputs == answer
    assert len(backend.requests) == (2 if leak else 1)
    assert len(fake_planner.requests) == 0
    first = backend.requests[0]
    assert first.direct_delivery is True
    assert (SOURCE_TABLE in first.input_data) is packed
    assert (SOURCE_GUIDANCE in first.system_instruction) is packed
    if packed:
        assert restore_evidence_handoff(first.input_data) == initial
    else:
        assert first.input_data == initial
    if leak:
        retry = backend.requests[-1]
        assert retry.node_attempt == 2 and retry.input_data == initial
        assert SOURCE_GUIDANCE not in retry.system_instruction
        assert result.usage["input_tokens"] == 25
        assert result.usage["output_tokens"] == 11


async def test_non_delivery_worker_request_keeps_original_input():
    raw = sample()
    goal = GoalSpec(objective="Collect evidence, do not synthesize", inputs=raw)
    req = ModelRequest("worker", "worker system", "Extract", raw, goal.output_schema.document(),
                       node_can_retry=True)
    backend = FakeModelClient([delivery()])
    await KarenWorkerModel(backend, pack_final_evidence=True).generate(req)
    assert backend.requests[0].input_data == raw
