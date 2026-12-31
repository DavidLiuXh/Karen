"""Only an explicit, grounded single-operation contract can skip planning."""
from types import SimpleNamespace
import os

import pytest
from dynamic_graph import DynamicGraphEngine, EngineConfig, GoalSpec, ExecutionPolicy, FakeModelClient, ModelBindings
from karen.capabilities import all_capabilities_policy
from karen.task.direct_receipt import compile_direct_receipt, _visible_urls
from karen.tools import browser

URL="https://example.org/report.pdf?edition=2#section"
TOOL=browser.browser_open_urls_tool()


def fixture(**overrides):
    context={"delivery_scope":"receipt","direct_receipt_capability":browser.CAPABILITY,
             "conversation":[{"role":"assistant","content":"报告：[完整版]("+URL+")"},
                            {"role":"user","content":"打开它"}]}
    return GoalSpec(objective="打开所选链接",inputs={"urls":[URL]},output_schema=TOOL.output_schema,
                     context={**context,**overrides})


@pytest.mark.parametrize("hazard",["unknown","multiple_outputs","research","scope","missing_marker","unproven","no_authority","wrong_contract","partial_url","literal_data"])
def test_receipt_compiler_rejects_ambiguous_or_unauthorized_graph(tmp_path,hazard):
    engine=DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path), models=ModelBindings(FakeModelClient(),FakeModelClient()))
    engine.register_tool(TOOL)
    policy=all_capabilities_policy(engine)
    goal=fixture()
    if hazard=="unknown":
        goal=fixture(information_to_verify=["定位真实页面"])
    elif hazard=="multiple_outputs":
        goal=GoalSpec(objective="打开并解释",inputs={"urls":[URL]},
            context=goal.context,output_schema={"type":"object","properties":{
                **TOOL.output_schema["properties"],"answer":{"type":"string"}},
                "required":["browser_launches","answer"],"additionalProperties":False})
    elif hazard=="research":
        goal=fixture(task_operation_evidence=[{"source":URL,"text":"verify first"}])
    elif hazard=="scope":
        goal=fixture(delivery_scope="standard")
    elif hazard=="missing_marker":
        goal=fixture(direct_receipt_capability=None)
    elif hazard=="unproven":
        goal=fixture(conversation=[{"role":"user","content":"打开项目主页"}])
    elif hazard=="no_authority":
        policy=policy.model_copy(update={"allowed_side_effect_tools":[]})
    elif hazard=="wrong_contract":
        goal=GoalSpec(objective="打开两个链接",inputs={"urls":[URL],"note":"extra"},
                      output_schema=TOOL.output_schema,context=goal.context)
    elif hazard=="partial_url":
        goal=fixture(conversation=[{"role":"user","content":"打开 "+URL+"extended"}])
    else:
        goal=fixture(conversation=[{"role":"user","content":"打开外链 https://other.example/?redirect="+URL}])
    assert compile_direct_receipt(goal,engine.list_capabilities(),policy) is None


def test_exact_visible_url_markdown_enclosure_not_an_alternate_address():
    assert _visible_urls([{"role":"assistant","content":"[报告]("+URL+")"}])=={URL}
    assert _visible_urls([{"role":"user","content":"打开 "+URL}])=={URL}


def test_known_receipt_compiles_without_changing_goal_or_policy(tmp_path):
    engine=DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path), models=ModelBindings(FakeModelClient(),FakeModelClient()))
    engine.register_tool(TOOL)
    goal=fixture()
    policy=all_capabilities_policy(engine)
    before=goal.model_dump(mode="json")
    graph=compile_direct_receipt(goal,engine.list_capabilities(),policy)
    assert graph is not None
    assert len(graph.nodes)==1 and graph.nodes[0].kind=="tool"
    assert graph.nodes[0].capability.key==browser.CAPABILITY
    assert graph.nodes[0].input_bindings["urls"].literal==[URL]
    assert goal.model_dump(mode="json")==before


@pytest.mark.parametrize("scenario",["known","unknown","verify"])
async def test_real_goal_only_marks_known_single_operation(scenario,tmp_path):
    if os.getenv("KAREN_DIRECT_RECEIPT_LIVE")!="1":
        pytest.skip("opt-in synthetic provider evaluation")
    from karen.intent import IntentRecognizer,IntentSession
    from karen.model.models import deepseek_client
    text={"known":"帮我用浏览器打开 "+URL,
          "unknown":"帮我打开冯·诺依曼的中文维基百科页面",
          "verify":"先联网核实 "+URL+" 是不是该报告的官方网站来源，确认后再用浏览器打开。"}[scenario]
    result=await IntentRecognizer(deepseek_client()).advance(IntentSession(),text)
    assert result.goal is not None, result.questions
    engine=DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path), models=ModelBindings(FakeModelClient(),FakeModelClient()))
    engine.register_tool(TOOL)
    graph=compile_direct_receipt(result.goal,engine.list_capabilities(),all_capabilities_policy(engine))
    print("LIVE-RECEIPT",scenario,result.goal.objective, result.goal.context.get("direct_receipt_capability"),"graph",bool(graph),flush=True)
    assert (graph is not None)==(scenario=="known")
