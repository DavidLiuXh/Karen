import asyncio
import json
from types import SimpleNamespace

import pytest
from dynamic_graph import CancellationToken, FakeModelClient, RunResult, ModelRequest
from dynamic_graph.execution.errors import ToolCallError
from jsonschema import validate

from karen.model.models import KarenPlannerModel
from karen.model.response import format_result
from karen.task.resources import ExecutionResources
from karen.tools import browser


def ctx():
    return SimpleNamespace(deadline=asyncio.get_running_loop().time() + 10,
                           cancellation_token=CancellationToken())


@pytest.mark.parametrize("invalid", [
    "file:///tmp/x", "javascript:alert(1)", "data:text/html,x", "mailto:user@example.org",
    "https://user:password@example.org", "https://example.org\\evil", "https://example.org/\nnext",
    "https://example.org/\u202evil", "https://example.org:65536", "https:///example.org",
    "https://%65xample.org/", "-a", "https://example.org/" + "a"*4096,
    "https://example.org:0/", "https://example.org/with space"
])
async def test_invalid_batch_never_partially_opens(invalid, monkeypatch):
    opened = []
    async def launch(*args):
        opened.append(args)
        return "requested"
    monkeypatch.setattr(browser, "_launch", launch)
    with pytest.raises(ToolCallError):
        await browser.browser_open_urls_tool().handler({"urls": ["https://example.org/", invalid]}, ctx())
    assert opened == []


async def test_general_batch_preserves_query_fragment_order_and_partial_status(monkeypatch):
    urls = ["https://example.org/photo.jpg?x=1&y=%2F#anchor", "http://example.org/document.pdf",
            "https://example.org/project", "https://例子.example/资料"]
    expected = ["requested", "failed", "unconfirmed", "requested"]
    seen = []
    async def launch(url, deadline):
        seen.append(url)
        return expected[len(seen)-1]
    monkeypatch.setattr(browser, "_launch", launch)
    tool = browser.browser_open_urls_tool()
    data = {"urls": [urls[0], urls[0], *urls[1:]]}
    validate(data, tool.input_schema)
    result = await tool.handler(data, ctx())
    validate(result, tool.output_schema)
    assert seen == urls
    assert result["browser_launches"] == [{"url": x, "status": y} for x,y in zip(urls, expected)]
    assert not tool.read_only and not tool.idempotent and not tool.reentrant


async def test_no_shell_and_exact_mac_argv(monkeypatch):
    target = "https://example.org/?a=1&b=2;echo%20x#frag"
    args = []
    class Process:
        async def wait(self):
            return 0
    async def spawn(*argv, **kwargs):
        args.append((argv,kwargs))
        return Process()
    monkeypatch.setattr(browser.sys, "platform", "darwin")
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    assert await browser._launch(target, ctx().deadline) == "requested"
    assert args[0][0] == ("/usr/bin/open", target)
    assert "shell" not in args[0][1]


async def test_approval_exact_targets_and_resource_concurrency(monkeypatch):
    guard = ExecutionResources()
    tool = guard.independent_effect(browser.browser_open_urls_tool())
    targets = ["https://example.org/a?x=1", "https://example.org/b"]
    raw = {"urls": [targets[0], targets[0], targets[1]]}
    resolved, summary = guard.approval_input(browser.CAPABILITY, False, raw)
    assert resolved == {"urls": targets}
    assert summary["parameter_summary"]["urls"] == targets
    with pytest.raises(ToolCallError):
        guard.approval_input(browser.CAPABILITY, False, {"urls":["file:///a"]})
    entered, release, other_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    async def launch(url, deadline):
        entered.set()
        await release.wait()
        return "requested"
    monkeypatch.setattr(browser, "_launch", launch)
    capability = SimpleNamespace(kind="tool", name=tool.name, version=tool.version)
    async def first():
        async with guard.run([capability]):
            return await tool.handler({"urls": targets}, ctx())
    async def other():
        async with guard.run([capability]):
            other_entered.set()
    task = asyncio.create_task(first())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        await asyncio.wait_for(other(), 2)
        assert other_entered.is_set()  # The launch capability does not serialize unrelated tasks.
    finally:
        release.set()
        await task


@pytest.mark.parametrize("status", ["requested", "failed", "unconfirmed", "not_requested"])
def test_user_facing_receipt_not_raw_json(status, tmp_path):
    url = "https://example.org/a"
    output = {"browser_launches": [{"url": url, "status": status}]}
    root = tmp_path / "artifacts"
    root.mkdir()
    artifact = root / "opened.json"
    artifact.write_text(json.dumps({"source_node":"open","capability":browser.CAPABILITY,"output":output}))
    result = RunResult(run_id="fixture", execution_status="COMPLETED", output_complete=True,
                       outputs=output, recording={"status":"complete","path":str(tmp_path)},
                       artifacts=[{"path":str(artifact),"node_id":"open","commit_state":"committed"}])
    rendered = format_result(result)
    assert url in rendered and "browser_launches" not in rendered
    assert ("已向浏览器发出打开请求" in rendered) == (status == "requested")
    assert ("不代表网页已加载" in rendered) == (status == "requested")


def test_failed_writer_retains_committed_launches_but_excludes_uncommitted(tmp_path):
    root = tmp_path / "artifacts"; root.mkdir()
    records = []
    for name, state, url in [("ok", "committed", "https://example.org/a"),
                             ("lost", "uncommitted", "https://example.org/b")]:
        path = root / (name+".json")
        path.write_text(json.dumps({"source_node": name, "capability": browser.CAPABILITY,
                                    "output":{"browser_launches":[{"url":url,"status":"requested"}]}}))
        records.append({"path": str(path), "node_id": name, "commit_state": state})
    result = RunResult(run_id="fixture", execution_status="FAILED", artifacts=records,
                       recording={"status":"complete","path":str(tmp_path)})
    rendered = format_result(result)
    assert "https://example.org/a" in rendered
    assert "https://example.org/b" not in rendered
    assert "不代表网页已加载" in rendered


async def test_planner_guidance_is_conditional_and_does_not_add_model_call():
    for catalog in ([], [{"kind":"tool","name":browser.NAME}]):
        backend = FakeModelClient([{"outcome":"blocked"}])
        await KarenPlannerModel(backend).generate(ModelRequest(
            "planner", "system", "task", {"goal":{}, "allowed_capabilities":catalog}, {}
        ))
        assert len(backend.requests)==1
        assert ("use browser.open_urls" in backend.requests[0].system_instruction)==bool(catalog)


@pytest.mark.parametrize("approve", [False, True])
@pytest.mark.parametrize("direct", [False, True])
async def test_browser_effect_requires_bound_approval_and_executes_once(tmp_path, monkeypatch, approve, direct):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, GraphSpec, ModelBindings
    from intent_helpers import ClarityAwareModel
    from karen import IntentRecognizer, IntentSession, Karen
    from karen.capabilities import all_capabilities_policy
    from karen.task import TaskInteraction, TaskManager
    from karen.task.storage import TaskStore
    from test_historical_task_routing import ownership, seed

    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    target = "https://example.org/report.pdf"
    request = "帮我用浏览器打开"
    answer = "报告链接：" + target
    task_id = "cafe0011"
    store = TaskStore(tmp_path / "tasks")
    seed(store, task_id, "找报告", answer)
    with store.db:
        store.db.execute("UPDATE task_turns SET approved_id='an-old-approval' WHERE task_id=?", (task_id,))
    called = []

    async def launch(url, deadline):
        called.append(url)
        return "requested"

    monkeypatch.setattr(browser, "_launch", launch)
    guard = ExecutionResources()
    definition = guard.independent_effect(browser.browser_open_urls_tool())
    model = ClarityAwareModel([
        {**ownership(1, (1,), direct=False), "history_basis": "result",
         "history_connections":[{"answer_index":1,"input_quote":request,"prior_quote":answer}]},
        {"decision":{"outcome":"ready","goal":{
            "objective":"Open the selected report in the browser",
            **({"delivery_scope":"receipt","direct_receipt_capability":browser.CAPABILITY} if direct else {}),
            "success_criteria":["Report actual launch receipt"],
            "inputs":{"urls":[target]},"input_schema":definition.input_schema,
            "output_schema":definition.output_schema,
        }}},
    ])
    engine = DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path / "runs"),
                                models=ModelBindings(FakeModelClient(), FakeModelClient()))
    engine.register_tool(definition)
    graph = GraphSpec.model_validate({
        "dsl_version":"1.0",
        "state_fields":{"browser_launches":{
            "value_schema":browser.LAUNCHES_SCHEMA,"update_schema":browser.LAUNCHES_SCHEMA,
            "initial":{"literal":[]},"reducer":{"name":"builtin.replace","version":"1.0.0"}}},
        "nodes":[{"id":"open_links","kind":"tool",
                  "capability":{"name":browser.NAME,"version":browser.VERSION},
                  "input_schema":definition.input_schema,"output_schema":definition.output_schema,
                  "input_bindings":{"urls":{"source":"input","pointer":"/urls"}},
                  "depends_on":[],"writes":[{"field":"browser_launches","output_pointer":"/browser_launches"}]}],
        "outputs":{"browser_launches":{"source":"state","field":"browser_launches","pointer":""}},
    })
    agent = Karen(intent=IntentRecognizer(model), engine=engine, resources=guard,
                  approved_call=store.approved_call, link_run=store.link_run)
    original_run_goal = agent._run_goal
    async def execute(session, _policy, token, task_id, turn_id, trace_id, workflow=None, **options):
        return await original_run_goal(session, all_capabilities_policy(engine), token, task_id,
                                       turn_id, trace_id, graph_spec=graph)
    if not direct:
        monkeypatch.setattr(agent, "_run_goal", execute)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = task_id
    try:
        await ui.accept_input(request)
        await manager.drain()
        assert ui.submitted_task_id == task_id
        assert manager.tasks[task_id].state == "waiting_approval" and not called, list(store.history(task_id))[-1]["error"]
        approval = json.loads(list(store.history(task_id))[-1]["approval_json"])
        assert approval["summary"]["parameter_summary"]["urls"] == [target]
        assert approval["approval_id"] != "an-old-approval"
        assert manager.decide_approval(approval["approval_id"], approved=approve)
        await manager.drain()
        task = manager.tasks[task_id]
        if approve:
            assert called == [target] and task.state == "completed"
            assert task.turn.result.outputs["browser_launches"] == [{"url":target,"status":"requested"}]
        else:
            assert not called and task.state == "cancelled"
    finally:
        await manager.close()
        store.close()


def test_model_authored_receipt_without_committed_tool_cannot_claim_opened():
    result = RunResult(run_id="fixture", execution_status="COMPLETED", output_complete=True,
                       outputs={"browser_launches":[{"url":"https://example.org/","status":"requested"}]})
    rendered = format_result(result)
    assert "不能确认已发出请求" in rendered
    assert "已向浏览器发出打开请求" not in rendered
