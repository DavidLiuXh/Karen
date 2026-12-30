"""Same-task attachment proof is not the complete task context."""
from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from karen.intent.recognizer import InputRouting, IntentRecognizer, IntentSession, Message


def message(role, content):
    return Message(role=role, content=content)


def routing(*, direct=False, historical=True, indices=(1,)):
    decision = InputRouting(
        input_types=["question"] if direct else ["task_request"],
        handling="respond" if direct else "assess",
        task_relation="continue",
        reason="verified earlier ownership evidence",
        conversation_answer=direct,
    )
    decision._task_answer_index = indices[0]
    if historical:
        decision._historical_answer_indices = indices
    return decision


def fixture_session(*, direct=False, historical=True):
    return IntentSession(
        reference_time_utc=datetime.now(UTC),
        messages=(
            message("user", "介绍星河数据系统"),
            message("assistant", "星河数据系统版本为1.0。"),
            message("user", "重新核实版本"),
            message("assistant", "核实后发现版本已经更新到2.0，前面1.0已过时。"),
            message("user", "星河数据系统有哪些架构特征？"),
        ),
        routing=routing(direct=direct, historical=historical),
    )


@pytest.mark.parametrize("historical", [True, False])
def test_later_verified_correction_reaches_the_next_stage(historical):
    session = fixture_session(historical=historical)
    sent = IntentRecognizer._model_inputs({"session": session})
    original = [m.content for m in session.messages]
    assert "2.0" in repr(sent)
    assert [m.content for m in session.messages] == original


def test_later_result_context_keeps_chronology_and_original_user_requirements():
    session = fixture_session()
    sent = IntentRecognizer._model_inputs({"session": session})
    assert sent["task_user_context"] == {
        "selected_message_indices": [0, 1, 4],
        "prior_user_messages": [{"message_index": 2, "content": "重新核实版本"}],
    }
    context = sent["task_result_context"]
    assert context == {
        "selected_message_indices": [0, 1, 4],
        "later_replies": [
            {"message_index": 3, "content": "核实后发现版本已经更新到2.0，前面1.0已过时。"},
        ],
        "omitted_reply_count": 0,
    }


def test_later_result_context_bounds_wire_and_keeps_latest_and_decisive_middle():
    from karen.intent.recognizer import TASK_RESULT_CONTEXT_BYTES

    unrelated = "非常长的中间背景" * 1200
    target = "https://example.org/revised.pdf?x=1#section"
    # A correction in the middle of an old, long reply can be important even
    # after later unrelated work. The latest result and ownership proof both
    # remain visible; the original ledger never changes.
    prefix = (
        message("user", "查找两份报告"),
        message("assistant", "第一份 https://example.org/first.pdf，第二份 https://example.org/old.pdf"),
        message("user", "核对第二份报告的链接"),
        message("assistant", f"{unrelated}\n\n第二份报告已订正为 {target}。\n\n{unrelated}"),
    )
    additional = tuple(
        entry for n in range(10)
        for entry in (message("user", f"补充无关背景{n}"), message("assistant", unrelated))
    )
    source = (*prefix, *additional, message("user", "感谢"), message("assistant", "最后一次答复。"),
              message("user", "打开第二份报告"))
    session = IntentSession(messages=source, routing=routing(), reference_time_utc=datetime.now(UTC))
    sent = IntentRecognizer._model_inputs({"session": session})
    context = sent["task_result_context"]
    assert target in repr(context)
    assert context["later_replies"][-1]["content"] == "最后一次答复。"
    assert context["omitted_reply_count"] > 0
    assert len(json.dumps(context, ensure_ascii=False, separators=(",", ":")).encode()) <= TASK_RESULT_CONTEXT_BYTES
    assert session.messages == source


@pytest.mark.parametrize("direct", [False, True])
async def test_context_reaches_clarity_answer_and_goal(direct):
    from intent_helpers import ClarityAwareModel

    fixture = fixture_session(direct=direct)
    model = ClarityAwareModel([{
        "decision": (
            {"outcome": "reply", "answer": "使用已经更新的2.0。"}
            if direct else {
                "outcome": "ready", "goal": {
                    "objective": "Investigate the current architecture",
                    "success_criteria": ["Use the current 2.0 version"],
                },
            }
        ),
    }])
    recognizer = IntentRecognizer(model)
    session = await recognizer.advance(
        IntentSession(messages=fixture.messages[:-1]), fixture.messages[-1].content,
        routing=fixture.routing,
    )
    assert len(model.requests) == (1 if direct else 2)
    for request in model.requests:
        assert "2.0" in repr(request.input_data["task_result_context"])
        assert "归属证据仅证明承接" in request.system_instruction
    if not direct:
        assert "2.0" in repr(session.goal.context["task_result_context"])
        assert "归属证据仅证明承接" in session.goal.context["execution_instruction"]


FIRST = "https://example.org/first.pdf"
OLD = "https://example.org/old.pdf"
REVISED = "https://example.org/revised.pdf?edition=2#section"
EARLY = f"检索结果：第一份研究报告 {FIRST}；第二份研究报告 {OLD}。"
CORRECTION = f"第二份研究报告链接已核实，之前的链接作废，替换为 {REVISED}。"


@pytest.mark.parametrize("explicit_old", [False, True])
@pytest.mark.parametrize("mode", ["offline", "live", "live_anchored"])
async def test_report_correction_reaches_exact_browser_goal_and_approval(tmp_path, monkeypatch, explicit_old, mode):
    """Run real admission, goal construction, graph and approval (no OS launch).

    Offline and live_anchored inject the same earlier, *verified* ownership
    citation to reproduce the handoff failure. In live mode the router is also
    the real model. Only synthetic context is sent to the provider.
    """
    import os

    from dynamic_graph import DynamicGraphEngine, EngineConfig, FakeModelClient, GraphSpec, ModelBindings
    from dynamic_graph.models.client import ModelResponse

    from karen import IntentRecognizer, IntentSession, Karen
    from karen.capabilities import all_capabilities_policy
    from karen.model.models import KarenPlannerModel, KarenWorkerModel, deepseek_client
    from karen.task import TaskInteraction, TaskManager
    from karen.task.resources import ExecutionResources
    from karen.task.storage import TaskStore
    from karen.tools import browser
    from test_historical_task_routing import append_exchange, ownership, seed
    from test_waiting_ownership_competition import seed_waiting

    if mode != "offline" and os.getenv("KAREN_HANDOFF_LIVE") != "1":
        pytest.skip("opt-in real DeepSeek synthetic context replay")
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    requested = "打开最初第二份研究报告的旧链接，不使用订正版本" if explicit_old else "打开第二份"
    target = OLD if explicit_old else REVISED
    launched = []

    async def launch(url, deadline):
        launched.append(url)
        return "requested"

    monkeypatch.setattr(browser, "_launch", launch)
    guard = ExecutionResources()
    tool = guard.independent_effect(browser.browser_open_urls_tool())
    backend = deepseek_client() if mode != "offline" else None
    requests = []
    usages = []

    class Model:
        @property
        def metadata(self):
            return getattr(backend, "metadata", {})

        async def generate(self, request):
            requests.append(request)
            if request.role == "intent_router" and mode != "live":
                # This is genuine, visible evidence, not a forged citation or
                # a forced admission; the actual validator/admission still runs.
                return ModelResponse({
                    **ownership(1, (1,), direct=False), "history_basis": "result",
                    "history_connections": [{"answer_index": 1, "input_quote": requested,
                                             "prior_quote": EARLY}],
                    "waiting_connection": None,
                })
            if backend is not None:
                response = await backend.generate(request)
                usages.append((request.role, response.usage))
                if request.role == "intent_router":
                    print("ROUTE", response.payload, flush=True)
                return response

            # A deterministic semantic double picks the original correction
            # only if present in its real stage inputs, not by supplied task ID.
            visible = repr(request.input_data)
            old_requested = "不使用订正版本" in request.input_data["messages"][-1]["content"]
            chosen = OLD if old_requested or REVISED not in visible else REVISED
            if request.role == "intent_clarity":
                return ModelResponse({
                    "known_referents": {"第二份研究报告": chosen},
                    "references": [], "selection_criteria": [], "questions": [],
                    "question_updates": [], "reason": "synthetic deterministic selection",
                })
            assert request.role == "intent"
            selected = request.input_data["clarity"]["known_referents"]["第二份研究报告"]
            return ModelResponse({"decision": {"outcome": "ready", "goal": {
                "objective": f"Open the selected report link {selected}",
                "success_criteria": ["Report the actual browser launch receipt"],
                "inputs": {"urls": [selected]}, "input_schema": tool.input_schema,
                "output_schema": tool.output_schema,
            }}})

    if backend is not None:
        planner = KarenPlannerModel(deepseek_client(reasoning_effort="medium"))
        worker = KarenWorkerModel(backend)
    else:
        planner = worker = FakeModelClient()
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=tmp_path / "runs"), models=ModelBindings(planner, worker),
    )
    engine.register_tool(tool)
    store = TaskStore(tmp_path / "tasks")
    owner = "cafe0011"
    waiting = "cafe0022"
    seed(store, owner, "查找两份公开研究报告", EARLY)
    filler = "无关背景资料，尚未产生新的研究结论。" * 200
    append_exchange(store, owner, "请核对第二份研究报告是否有新版链接",
                    f"{filler}\n\n{CORRECTION}\n\n{filler}")
    seed_waiting(store, waiting, "下载另一个项目的调查报告", "请提供另一个项目报告的下载版本。")
    agent = Karen(intent=IntentRecognizer(Model(), capabilities=engine.list_capabilities),
                  engine=engine, resources=guard, approved_call=store.approved_call, link_run=store.link_run)
    if backend is None:
        graph = GraphSpec.model_validate({
            "dsl_version": "1.0",
            "state_fields": {"browser_launches": {
                "value_schema": browser.LAUNCHES_SCHEMA, "update_schema": browser.LAUNCHES_SCHEMA,
                "initial": {"literal": []}, "reducer": {"name": "builtin.replace", "version": "1.0.0"},
            }},
            "nodes": [{
                "id": "open_links", "kind": "tool", "capability": {"name": browser.NAME, "version": browser.VERSION},
                "input_schema": tool.input_schema, "output_schema": tool.output_schema,
                "input_bindings": {"urls": {"source": "input", "pointer": "/urls"}},
                "depends_on": [], "writes": [{"field": "browser_launches", "output_pointer": "/browser_launches"}],
            }],
            "outputs": {"browser_launches": {"source": "state", "field": "browser_launches", "pointer": ""}},
        })
        original_run_goal = agent._run_goal

        async def execute(session, _policy, token, task_id, turn_id, trace_id, workflow=None, **options):
            assert session.goal.inputs["urls"] == [target]
            assert REVISED in repr(session.goal.context)
            return await original_run_goal(
                session, all_capabilities_policy(engine), token, task_id, turn_id, trace_id, graph_spec=graph,
            )

        monkeypatch.setattr(agent, "_run_goal", execute)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = owner
    try:
        await ui.accept_input(requested)
        await manager.drain()
        assert ui.submitted_task_id == owner
        assert len([r for r in requests if r.role == "intent_router"]) == 1
        assert manager.tasks[waiting].state == "waiting"
        assert len(list(store.history(waiting))) == 1
        stages = [r for r in requests if r.role in ("intent_clarity", "intent")]
        assert stages
        for request in stages:
            assert REVISED in repr(request.input_data)
            assert "另一个项目报告的下载版本" not in repr(request.input_data)
        row = list(store.history(owner))[-1]
        task = manager.tasks[owner]
        print("BEFORE APPROVAL", mode, explicit_old, task.state, row["error"], row["approval_json"], flush=True)
        assert task.state == "waiting_approval" and not launched
        # The exact parameter summary is part of bound approval; no old or
        # duplicate URL can launch under a successful approval for another URL.
        approval = json.loads(row["approval_json"])
        assert approval["tool"] == browser.CAPABILITY
        assert approval["summary"]["parameter_summary"]["urls"] == [target]
        # The goal must carry the same target as the approval. Inspect actual
        # persisted resume session when in approval wait.
        durable = store.session(owner)
        assert durable.goal is not None
        print("GOAL", durable.goal.inputs, durable.goal.objective, flush=True)
        # Verify the selected execution input, not merely the presence of
        # the link in the full context containing both versions.
        input_wire = json.dumps(durable.goal.inputs, ensure_ascii=False)
        assert target in input_wire
        if not explicit_old:
            assert OLD not in input_wire
        assert manager.decide_approval(approval["approval_id"], approved=True)
        await manager.drain()
        task = manager.tasks[owner]
        assert task.state == "completed" and launched == [target]
        assert task.turn.result.outputs["browser_launches"] == [{"url": target, "status": "requested"}]
        print("HANDOFF", mode, explicit_old, usages, task.turn.result.usage, flush=True)
    finally:
        await manager.close()
        store.close()


def test_later_replies_use_complementary_query_evidence_not_repeated_word_counts():
    """A relevant newer correction must not be pushed out by redundant replies."""
    old = "旧版计费规则沿用每秒1元。"
    corrected = "已核实修订费率：每秒2元。"
    pairs = [
        message("user", "核对计费规则"), message("assistant", old),
        message("user", "再次核实修订费率"), message("assistant", corrected),
    ]
    for i in range(12):
        pairs.extend([
            message("user", "继续介绍计费规则及其适用系统"),
            message("assistant", f"计费规则及其适用系统的背景说明第{i}次。"),
        ])
    pairs.append(message("user", "计费规则及其适用系统的修订费率是多少？"))
    session = IntentSession(
        messages=tuple(pairs), routing=routing(), reference_time_utc=datetime.now(UTC),
    )
    context = IntentRecognizer._model_inputs({"session": session})["task_result_context"]
    replies = context["later_replies"]
    assert replies[0] == {"message_index": 3, "content": corrected}
    assert replies[-1]["message_index"] == len(pairs) - 2
    assert len(replies) <= 6 and context["omitted_reply_count"] > 0
