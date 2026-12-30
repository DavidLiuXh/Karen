from types import SimpleNamespace
from datetime import UTC, datetime

import pytest
from dynamic_graph import FakeModelClient, ModelRequest, RunResult
from dynamic_graph.planning.prompts import resources
from pydantic import ValidationError

from karen.intent.recognizer import GoalDraft, IntentRecognizer, IntentSession, InputRouting, Ready
from karen.model.models import KarenPlannerModel
from karen.model.response import format_task_event


def session_for(scope):
    draft = GoalDraft(objective="Locate the public resource", success_criteria=["Provide accessible links"],
                      delivery_scope=scope)
    routing = InputRouting(input_types=["task_request"], handling="assess", task_relation="new", reason="lookup")
    session = IntentSession(routing=routing, reference_time_utc=datetime(2026, 12, 30, tzinfo=UTC))
    return IntentRecognizer._build_goal({"session": session, "decision": Ready(outcome="ready", goal=draft)})["session"]


def test_scope_has_safe_legacy_default_and_is_validated():
    assert GoalDraft(objective="Explain", success_criteria=["Explain"]).delivery_scope == "standard"
    with pytest.raises(ValidationError):
        GoalDraft(objective="Explain", success_criteria=["Explain"], delivery_scope="anything")
    assert session_for("lookup").goal.context["delivery_scope"] == "lookup"
    assert "delivery_scope" not in session_for("standard").goal.context


@pytest.mark.parametrize("scope", ["lookup", "standard"])
async def test_planner_scope_does_not_add_calls_or_remove_tools(scope):
    session = session_for(scope)
    system, task, schema, _ = resources("en")
    backend = FakeModelClient([{"response_version":"1.0", "outcome":"blocked", "diagnostics":[]}])
    catalog = [{"kind":"tool", "name":"deepseek.fetch_search_results"},
               {"kind":"tool", "name":"deepseek.search_followup"}]
    await KarenPlannerModel(backend).generate(ModelRequest(
        "planner", system, task, {"goal": session.goal.model_dump(mode="json"), "allowed_capabilities": catalog}, schema))
    assert len(backend.requests) == 1
    req = backend.requests[0]
    assert req.input_data["allowed_capabilities"] == catalog
    assert ("For a bounded resource lookup" in req.system_instruction) == (scope == "lookup")
    assert ("For material gaps in first-pass evidence" in req.system_instruction or
            "Only for in-depth research" in req.system_instruction) == (scope == "standard")


@pytest.mark.parametrize("scope,complete", [("lookup", True), ("standard", True), ("lookup", False)])
def test_shared_delivery_keeps_links_and_limitations_and_preserves_raw_result(scope, complete):
    result = RunResult(run_id="fixture", execution_status="COMPLETED", output_complete=complete,
                       outputs={"answer": "Here are useful resources.",
                                "evidence": [{"source": "https://example.org/a", "text": "Long excerpt."},
                                             {"source": "https://example.org/a", "text": "Other excerpt."},
                                             {"source": "https://example.org/b", "text": "More excerpt."}],
                                "limitations": ["Access to the original is unconfirmed."]})
    before = result.model_dump_json()
    event = SimpleNamespace(state="completed", error=None,
                            turn=SimpleNamespace(session=session_for(scope), result=result))
    text = format_task_event(event)
    assert "https://example.org/a" in text and "https://example.org/b" in text
    assert "Access to the original is unconfirmed." in text
    if scope == "lookup" and complete:
        assert "Long excerpt." not in text
        assert text.count("https://example.org/a") == 1
    else:
        assert "Long excerpt." in text
    assert result.model_dump_json() == before


@pytest.mark.parametrize("answer,complete,expected", [
    ("Results: [1][2]", True, "Long excerpt."),
    ("[Resource](https://example.org/a)", True, "https://example.org/b"),
    ("", True, "Long excerpt."),
])
def test_compact_lookup_does_not_break_citation_mapping_or_empty_answer(answer, complete, expected):
    result = RunResult(run_id="fixture", execution_status="COMPLETED", output_complete=complete,
                       outputs={"answer": answer, "evidence": [
                           {"source":"https://example.org/a","text":"Long excerpt."},
                           {"source":"https://example.org/b","text":"Another excerpt."},
                           {"source":"https://example.org/c","text":"Third excerpt."}],
                           "limitations":[]})
    event=SimpleNamespace(state="completed",error=None,turn=SimpleNamespace(session=session_for("lookup"),result=result))
    assert expected in format_task_event(event)
    assert "Long excerpt." in format_task_event(event,json_output=True)

@pytest.mark.parametrize("scope,repair,fast", [("lookup",False,True),("lookup",True,False),("standard",False,False)])
async def test_simple_lookup_uses_fast_planner_only_for_initial_generation(scope,repair,fast):
    goal=session_for(scope).goal.model_dump(mode="json")
    system,task,schema,_=resources("en")
    payload={"response_version":"1.0","outcome":"blocked","diagnostics":[]}
    standard=FakeModelClient([payload])
    lookup=FakeModelClient([payload])
    data={"goal":goal,"allowed_capabilities":[]}
    if repair:
        data["repair"]={"attempt":2,"force_full":True}
    await KarenPlannerModel(standard,lookup_model=lookup).generate(ModelRequest("planner",system,task,data,schema))
    assert len(lookup.requests)==int(fast)
    assert len(standard.requests)==int(not fast)


def test_empty_llm_receiver_inherits_exact_source_contract_without_changing_binding():
    from karen.model.models import _inherit_bound_llm_object_schemas
    source={"type":"object","properties":{"items":{"type":"array","items":{"type":"string"}}},
            "required":["items"],"additionalProperties":False}
    target={"type":"object","additionalProperties":False}
    binding={"source":"state","field":"fetch","pointer":""}
    nodes=[{"id":"writer","kind":"llm","input_schema":{"type":"object","properties":{"data":target}},
            "input_bindings":{"data":binding}}]
    fields={"fetch":{"value_schema":source}}
    _inherit_bound_llm_object_schemas(nodes,fields)
    assert nodes[0]["input_schema"]["properties"]["data"] == source
    assert nodes[0]["input_bindings"]["data"] == binding
    assert fields["fetch"]["value_schema"] == source


def test_nonempty_or_tool_receivers_are_not_rewritten():
    from karen.model.models import _inherit_bound_llm_object_schemas
    source={"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":False}
    for kind,props in [("tool",{}),("llm",{"different":{"type":"string"}})]:
        target={"type":"object","properties":props,"additionalProperties":False}
        nodes=[{"kind":kind,"input_schema":{"properties":{"data":target}},
                "input_bindings":{"data":{"source":"state","field":"fetch","pointer":""}}}]
        _inherit_bound_llm_object_schemas(nodes,{"fetch":{"value_schema":source}})
        assert nodes[0]["input_schema"]["properties"]["data"]==target


@pytest.mark.parametrize("literal",[{},[],"",None])
def test_type_repair_must_not_discard_an_existing_data_binding(literal):
    from karen.model.models import _discarded_repair_input
    old={"id":"compose","input_bindings":{"source":{"source":"state","field":"search","pointer":""}}}
    new={"id":"compose","input_bindings":{"source":{"literal":literal}}}
    repair={"previous_response":{"graph":{"nodes":[old]}},"validation_errors":[
        {"code":"TYPE_COMPATIBILITY_UNPROVEN","path":"/nodes/0/input_bindings/source"}]}
    assert _discarded_repair_input(repair,{"nodes":[new]})
    assert not _discarded_repair_input(repair,{"nodes":[old]})

async def test_lookup_marker_reaches_only_the_actual_user_answer_writer_without_new_call():
    from karen.model.models import KarenWorkerModel, _mark_lookup_answer_writer
    from karen.model.prompts import LOOKUP_WRITER_MARKER
    from dynamic_graph import GoalSpec
    nodes=[{"kind":"llm","id":"collect","instruction":"Extract","writes":[{"field":"evidence"}]},
           {"kind":"llm","id":"write","instruction":"Write","writes":[{"field":"answer"}]}]
    graph={"nodes":nodes, "outputs":{"answer":{"source":"state","field":"answer","pointer":""}}}
    _mark_lookup_answer_writer(graph)
    assert LOOKUP_WRITER_MARKER not in nodes[0]["instruction"]
    assert LOOKUP_WRITER_MARKER in nodes[1]["instruction"]
    _mark_lookup_answer_writer(graph)
    assert nodes[1]["instruction"].count(LOOKUP_WRITER_MARKER)==1
    payload={"answer":"links","evidence":[],"limitations":[]}
    model=FakeModelClient([payload])
    await KarenWorkerModel(model).generate(ModelRequest(
        "worker","system",nodes[1]["instruction"],{},GoalSpec(objective="lookup").output_schema.document(),direct_delivery=True))
    assert len(model.requests)==1
    assert "只要已有结果满足本轮目标" in model.requests[0].system_instruction
