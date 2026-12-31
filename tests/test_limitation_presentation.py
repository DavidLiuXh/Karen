"""Presentation metadata never changes graph outputs or material limitations."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from dynamic_graph import (
    DynamicGraphEngine, EngineConfig, ExecutionPolicy, FakeModelClient, GoalSpec,
    ModelBindings, ModelRequest, RunResult,
)
from karen import IntentSession, Karen
from karen.model.limitation_presentation import (
    WIRE_FIELD, RECORDING_FIELD, finalize_presentation, hidden_limitation_indices,
    limitation_presentation_scope, presentation_wire, record_internal_limitations,
    split_presentation,
)
from karen.model.models import LEGACY_LIMITATION_SCHEMA, KarenWorkerModel
from karen.model.response import format_result, format_task_event
from test_final_evidence_handoff import graph_for

ANSWER = "已经找到了公开报告；附录仍未公开。"
INTERNAL = "处理时去除了重复的检索结果。"
MATERIAL = "报告中的测年数据尚未通过原始论文核实。"
OUTPUT = {"answer": ANSWER, "evidence": [], "limitations": [INTERNAL, MATERIAL]}


def goal(legacy=False, objective="介绍公开报告中的主要发现", **kwargs):
    result = GoalSpec(objective=objective, **kwargs)
    document = result.output_schema.document()
    document["properties"]["limitations"] = (LEGACY_LIMITATION_SCHEMA if legacy else
                                              {"type": "array", "items": {"type": "string"}})
    return GoalSpec.model_validate({**result.model_dump(mode="json"), "output_schema": document})


@pytest.mark.parametrize("legacy", [False, True])
async def test_real_engine_delivery_uses_one_call_and_retains_complete_raw_result(tmp_path, legacy):
    g = goal(legacy)
    graph = graph_for(g)
    backend = FakeModelClient([{**OUTPUT, WIRE_FIELD: [0]}])
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=tmp_path),
        models=ModelBindings(FakeModelClient(), KarenWorkerModel(backend)),
    )
    agent = Karen(intent=None, engine=engine)
    result, _ = await agent._run_goal(
        IntentSession(goal=g), ExecutionPolicy(), None, None, None, "test", graph_spec=graph,
    )
    assert result.execution_status == "COMPLETED" and result.output_complete
    assert len(backend.requests) == 1
    assert WIRE_FIELD in backend.requests[0].output_schema["properties"]
    assert WIRE_FIELD not in g.output_schema.properties
    assert WIRE_FIELD not in graph.nodes[0].output_schema.properties
    raw = json.loads((Path(result.recording["path"]) / "result.json").read_text())
    expected = {**OUTPUT, "limitations": [{"description": t} for t in OUTPUT["limitations"]]} if legacy else OUTPUT
    assert result.outputs == expected == raw["outputs"]
    assert hidden_limitation_indices(result) == {0}
    render = format_result(result)
    assert INTERNAL not in render and MATERIAL in render and "限制说明：" in render
    event = SimpleNamespace(state="completed", error=None, turn=SimpleNamespace(
        result=result, session=IntentSession(goal=g),
    ))
    assert format_task_event(event) == render
    json_result = json.loads(format_task_event(event, json_output=True))
    assert json_result["outputs"] == expected and WIRE_FIELD not in json_result["outputs"]


@pytest.mark.parametrize("indices", [
    None, [], [-1], [2], [True], [0, 0], [0, "1"], "0", {"index": 0},
])
def test_malformed_or_absent_selection_fails_open(indices):
    g = goal()
    with limitation_presentation_scope(g) as scope:
        record_internal_limitations(OUTPUT, indices)
        result = finalize_presentation(RunResult(
            run_id="fixture", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
        ), scope)
    assert not hidden_limitation_indices(result)
    assert INTERNAL in format_result(result) and MATERIAL in format_result(result)


@pytest.mark.parametrize("change", ["failed", "incomplete", "cancelled", "changed_output", "empty_answer", "bad_version"])
def test_not_hidden_if_incomplete_or_metadata_no_longer_matches(change):
    with limitation_presentation_scope(goal()) as scope:
        record_internal_limitations(OUTPUT, [0])
        result = finalize_presentation(RunResult(
            run_id="fixture", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
        ), scope)
    if change == "failed":
        result = result.model_copy(update={"execution_status": "FAILED"})
    elif change == "cancelled":
        result = result.model_copy(update={"execution_status": "CANCELLED"})
    elif change == "incomplete":
        result = result.model_copy(update={"output_complete": False})
    elif change == "changed_output":
        result = result.model_copy(update={"outputs": {**OUTPUT, "answer": "另一轮答复"}})
    elif change == "empty_answer":
        result = result.model_copy(update={"outputs": {**OUTPUT, "answer": ""}})
    else:
        result = result.model_copy(update={"recording": {
            RECORDING_FIELD: {**result.recording[RECORDING_FIELD], "version": 2},
        }})
    assert not hidden_limitation_indices(result)
    assert INTERNAL in format_result(result) and MATERIAL in format_result(result)


@pytest.mark.parametrize("hazard", ["custom", "not_final", "disabled", "large_intent", "no_scope"])
async def test_custom_and_nonfinal_contracts_are_unchanged(monkeypatch, hazard):
    g = goal()
    if hazard == "custom":
        g = GoalSpec(objective="原样交付结构", output_schema={
            "type": "object", "properties": {
                "limitations": {"type": "array", "items": {"type": "string"}},
            }, "required": ["limitations"], "additionalProperties": False,
        })
    if hazard == "large_intent":
        g = goal(objective="甲" * 1500)
    if hazard == "disabled":
        monkeypatch.setenv("KAREN_LIMITATION_PRESENTATION", "full")
    data = OUTPUT if hazard != "custom" else {"limitations": [MATERIAL]}
    schema = g.output_schema.document()
    request = ModelRequest("worker", "system", "task", {}, schema, direct_delivery=hazard != "not_final")
    backend = FakeModelClient([data])
    with limitation_presentation_scope(None if hazard == "no_scope" else g):
        result = await KarenWorkerModel(backend).generate(request)
    assert result.payload == data
    assert backend.requests[0].output_schema == schema


async def test_valid_different_task_and_retry_do_not_hide_previous_indices():
    g = goal()
    ready, done = asyncio.Event(), asyncio.Event()
    async def first():
        with limitation_presentation_scope(g) as scope:
            record_internal_limitations(OUTPUT, [0])
            ready.set()
            await done.wait()
            result = finalize_presentation(RunResult(
                run_id="first", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
            ), scope)
            assert hidden_limitation_indices(result) == {0}
            # A new final attempt returning no classification must fail open.
            presentation_wire(g.output_schema.document(), final_delivery=True)
            retry = split_presentation(OUTPUT, enabled=True)
            record_internal_limitations(*retry)
            assert not hidden_limitation_indices(finalize_presentation(RunResult(
                run_id="retry", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
            ), scope))
    async def second():
        await ready.wait()
        try:
            with limitation_presentation_scope(g) as scope:
                result = finalize_presentation(RunResult(
                    run_id="second", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
                ), scope)
                assert not hidden_limitation_indices(result)
        finally:
            done.set()
    await asyncio.gather(first(), second())


@pytest.mark.parametrize("scenario", ["lookup", "research", "operation", "explicit"])
async def test_live_classification_on_synthetic_deliverables(tmp_path, scenario):
    if os.getenv("KAREN_LIMITATION_VISIBILITY_LIVE") != "1":
        pytest.skip("opt-in synthetic provider acceptance")
    from karen.model.models import deepseek_client
    fixtures = {
        "lookup": ("给我几个公开报告的可用链接，不需要过程", "已找到两份报告： https://example.org/a 和 https://example.org/b。",
                   ["检索去除了重复链接。", "没有检查页面使用的 CSS 样式。"], {0, 1}),
        "research": ("解释某考古发现是否确证了年代及其依据", "报道提到年代约为公元前 3000 年。",
                     ["检索去除了重复链接。", "没有取得原始测年数据，年代仍不能独立核实。"], {0}),
        "operation": ("用浏览器打开指定的两个网页", "第一个链接已向浏览器发出打开请求；第二个链接打开失败。",
                      ["没有事后检查第一个页面的渲染样式。", "第二个链接打开失败，因为网络不可达。"], {0}),
        "explicit": ("逐项列出本次核验的全部局限和过程，包括未检查的内容", "两项限制如下。",
                     ["检索去除了重复链接。", "没有核对原始实验的样本总数。"], set()),
    }
    objective, answer, limits, expected = fixtures[scenario]
    g = goal(objective=objective, inputs={
        "answer_draft": answer, "all_limitations": limits,
    })
    schema = g.output_schema.document()
    request = ModelRequest(
        "worker", "你是负责最终交付的模型。", "测试固定材料：逐字复制 answer_draft 到 answer，逐字复制 all_limitations 到 limitations，evidence=[]。按展示规则选择下标。",
        g.inputs, schema, direct_delivery=True,
    )
    with limitation_presentation_scope(g) as scope:
        response = await KarenWorkerModel(deepseek_client()).generate(request)
        assert response.payload == {"answer": answer, "evidence": [], "limitations": limits}
        result = finalize_presentation(RunResult(
            run_id="live", execution_status="COMPLETED", output_complete=True, outputs=response.payload,
        ), scope)
    print(scenario, hidden_limitation_indices(result), response.usage, flush=True)
    assert hidden_limitation_indices(result) == expected


async def test_explicit_full_delivery_is_a_hard_program_gate():
    from karen.intent import IntentRecognizer, InputRouting
    from intent_helpers import ClarityAwareModel
    answer = {"decision": {"outcome": "ready", "goal": {
        "objective": "列出所有验证限制与过程",
        "success_criteria": ["完整呈现核验信息"],
        "full_limitation_delivery": True,
    }}}
    routing = InputRouting(input_types=["task_request"], handling="assess",
                           task_relation="new", reason="fixture")
    model = ClarityAwareModel([answer])
    session = await IntentRecognizer(model).advance(
        IntentSession(), "核验报告并列出完整的限制和过程", routing=routing,
    )
    assert session.goal.context["full_limitation_delivery"] is True
    backend = FakeModelClient([OUTPUT])
    schema = session.goal.output_schema.document()
    with limitation_presentation_scope(session.goal) as scope:
        assert scope is None
        response = await KarenWorkerModel(backend).generate(ModelRequest(
            "worker", "system", "task", {}, schema, direct_delivery=True,
        ))
        assert WIRE_FIELD not in backend.requests[0].output_schema["properties"]
        expected = OUTPUT if schema["properties"]["limitations"]["items"]["type"] == "string" else {
        **OUTPUT, "limitations": [{"description": t} for t in OUTPUT["limitations"]]}
    assert response.payload == expected


async def test_live_goal_preserves_explicit_request_for_full_limitations():
    if os.getenv("KAREN_LIMITATION_VISIBILITY_LIVE") != "1":
        pytest.skip("opt-in synthetic provider acceptance")
    from karen.intent import IntentRecognizer, InputRouting
    from karen.model.models import deepseek_client
    routing = InputRouting(input_types=["task_request"], handling="assess",
                           task_relation="new", reason="fixture")
    text = "请联网核查 https://example.org/report.pdf 中报告的主要结论，并逐项列出本次核验的全部限制、未检查内容及过程，包括通常仅供内部使用的细节。"
    session = await IntentRecognizer(deepseek_client()).advance(IntentSession(), text, routing=routing)
    assert session.goal is not None, session.questions
    assert session.goal.context.get("full_limitation_delivery") is True
    with limitation_presentation_scope(session.goal) as scope:
        assert scope is None


def test_user_requested_full_limitations_override_even_valid_old_display_metadata():
    output = {**OUTPUT, "limitations": [INTERNAL, "PLANNING_BLOCKED", MATERIAL]}
    with limitation_presentation_scope(goal()) as scope:
        record_internal_limitations(output, [0])
        result = finalize_presentation(RunResult(
            run_id="fixture", execution_status="COMPLETED", output_complete=True, outputs=output,
        ), scope)
    assert INTERNAL not in format_result(result)
    assert "PLANNING_BLOCKED" not in format_result(result)
    full_goal = GoalSpec(objective="完整列出所有限制", context={"full_limitation_delivery": True})
    event = SimpleNamespace(state="completed", error=None, turn=SimpleNamespace(
        result=result, session=IntentSession(goal=full_goal),
    ))
    render = format_task_event(event)
    assert all(item in render for item in output["limitations"])


def test_opt_out_also_reveals_previously_classified_result(monkeypatch):
    with limitation_presentation_scope(goal()) as scope:
        record_internal_limitations(OUTPUT, [0])
        result = finalize_presentation(RunResult(
            run_id="fixture", execution_status="COMPLETED", output_complete=True, outputs=OUTPUT,
        ), scope)
    assert hidden_limitation_indices(result) == {0}
    monkeypatch.setenv("KAREN_LIMITATION_PRESENTATION", "full")
    assert hidden_limitation_indices(result) == set()
    assert INTERNAL in format_result(result)


@pytest.mark.parametrize("mode", ["json_schema", "function_calling"])
async def test_strict_provider_preserves_original_request_schema(mode):
    class StrictBackend(FakeModelClient):
        @property
        def metadata(self):
            return {"mode": mode}
    g = goal()
    schema = g.output_schema.document()
    backend = StrictBackend([OUTPUT])
    with limitation_presentation_scope(g):
        response = await KarenWorkerModel(backend).generate(ModelRequest(
            "worker", "system", "task", {}, schema, direct_delivery=True,
        ))
    assert backend.requests[0].output_schema == schema
    assert response.payload == OUTPUT
