import pytest

from datetime import UTC, datetime
from types import SimpleNamespace

from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import Message
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore


def seed(store, task_id, question, answer, *, project=None, source_key=None):
    session = IntentSession(
        user_context={"project_id": project}, reply=answer,
        messages=(Message(role="user", content=question), Message(role="assistant", content=answer)),
    )
    turn_id = task_id + "-fixture"
    store.enqueue(task_id, question, session, turn_id, question, datetime.now(UTC), 1,
                  source_key=source_key)
    store.start(turn_id)
    store.settle(task_id, turn_id, session, "completed")
    return session


def route(*, direct=True, relation="continue", index=1):
    return {"input_types": ["question"] if direct else ["task_request"],
            "handling": "respond" if direct else "assess", "task_relation": relation,
            "conversation_answer": direct, "reason": "isolated fixture",
            **({"task_answer_index": index} if index is not None else {})}


def reply(text):
    return {"decision": {"outcome": "reply", "answer": text}}


async def test_unique_historical_artifact_reuses_durable_task_after_switch(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "整理存储报告", "文件为 alpha.md，结论是先做延迟基线。")
    seed(store, "cafe0022", "研究一个新问题", "这是当前焦点。")
    model = FakeModelClient([route(relation="new", index=None), route(), reply("先做延迟基线。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = "cafe0022"
    try:
        text = "上次的 alpha.md 主要结论是什么？"
        await ui.accept_input(text)
        await manager.drain()
        assert ui.submitted_task_id == "cafe0011"
        assert len(manager.tasks) == 2 and manager.tasks["cafe0022"].turn_count == 1
        assert list(store.history("cafe0011"))[-1]["text"] == text
        assert manager.tasks["cafe0011"].turn.response == "先做延迟基线。"
    finally:
        await manager.close()
        store.close()

async def test_counted_reference_reopens_matching_collection_without_using_other_projects(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "仰韶论文清单", "整理了16篇论文。", project="study")
    seed(store, "cafe0022", "仰韶论文清单", "另一个项目的16篇论文。", project="other")
    model = FakeModelClient([route(), reply("这份是筛选后保留的16篇。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession(user_context={"project_id": "study"}))
    try:
        await ui.accept_input("仰韶那16篇论文，是筛选后保留的吗？")
        await manager.drain()
        assert ui.submitted_task_id == "cafe0011"
        assert manager.tasks["cafe0022"].session is None
        assert "另一个项目" not in repr([r.input_data for r in model.requests])
        assert len(model.requests) == 2
    finally:
        await manager.close()
        store.close()


async def test_two_possible_tasks_hold_the_raw_request_without_execution(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "仰韶论文", "仰韶公开论文清单。")
    seed(store, "cafe0022", "龙山论文", "龙山公开论文清单。")
    seed(store, "cafe0033", "私有项目论文", "第三份论文清单。", project="private")
    model = FakeModelClient()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        text = "继续下载那几篇"
        answer = await ui.accept_input(text)
        assert "/use cafe0011" in answer and "/use cafe0022" in answer
        assert "cafe0033" not in answer
        assert ui.historical_pending and ui.pending[0] == text and ui.submitted_task_id is None
        assert len(manager.tasks) == 3 and not model.requests
        assert all(len(list(store.history(task_id))) == 1 for task_id in manager.tasks)
    finally:
        await manager.close()
        store.close()


async def test_file_collision_does_not_auto_attach_even_with_a_focus(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "项目甲报告", "文件为 alpha.md。")
    seed(store, "cafe0022", "项目乙报告", "文件也为 alpha.md。")
    model = FakeModelClient([route()])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = "cafe0022"
    try:
        answer = await ui.accept_input("检查上次 alpha.md 的图表")
        assert "/use cafe0011" in answer and "/use cafe0022" in answer
        assert ui.historical_pending and ui.submitted_task_id is None
        assert len(model.requests) == 1
    finally:
        await manager.close()
        store.close()


async def test_local_miss_keeps_independent_question_on_original_model_path(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "介绍仰韶文化", "介绍了早中晚三期。")
    model = FakeModelClient([route(relation="new", index=None), reply("与考古地层有关。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())

    try:
        assert await ui.accept_input("仰韶分期一般用哪些方法？") == "与考古地层有关。"
        assert ui.submitted_task_id is None and len(model.requests) == 2
    finally:
        await manager.close()
        store.close()


async def test_shared_ledger_is_not_an_automatic_history_source(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "私有项目报告", "alpha.md 不该自动曝光。")
    model = FakeModelClient([route(relation="new", index=None), reply("请提供文件。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    manager.attach_weixin(agent, "offline-account", "offline-owner")
    ui = TaskInteraction(manager, IntentSession())
    try:
        assert await ui.accept_input("上次 alpha.md 结论是什么？") == "请提供文件。"
        assert manager.tasks["cafe0011"].session is None and ui.submitted_task_id is None
        assert "不该自动曝光" not in repr([request.input_data for request in model.requests])
    finally:
        await manager.close()
        store.close()


async def test_unverified_model_anchor_never_admits_the_request(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "试验文件", "已保存 alpha.md。")
    model = FakeModelClient([route(index=None)])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        assert "/use cafe0011" in await ui.accept_input("把上次的 alpha.md 发出去")
        assert ui.pending[0] == "把上次的 alpha.md 发出去" and ui.submitted_task_id is None
        assert len(list(store.history("cafe0011"))) == 1
    finally:
        await manager.close()
        store.close()

async def test_missing_older_file_needs_addressing_not_new_execution(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "公开报告", "目标文件是 beta.md。")
    model = FakeModelClient()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        text = "把上次的 alpha.md 发出去"
        result = await ui.accept_input(text)
        assert "没能核实" in result and ui.pending[0] == text
        assert ui.submitted_task_id is None and not model.requests
    finally:
        await manager.close()
        store.close()


async def test_explicit_new_bypasses_recovery_even_for_a_matching_file(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "旧报告", "旧报告名是 alpha.md。")
    model = FakeModelClient([route(relation="new", index=None), reply("这是新任务。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        await ui.accept_input("/new 上次的 alpha.md 换一种写法")
        await manager.drain()
        assert ui.submitted_task_id != "cafe0011" and len(manager.tasks) == 2
        assert manager.tasks["cafe0011"].turn_count == 1
    finally:
        await manager.close()
        store.close()


async def test_standalone_weixin_candidate_requires_the_current_owner_namespace(tmp_path):
    import sqlite3

    store = TaskStore(tmp_path)
    agent = Karen(intent=IntentRecognizer(FakeModelClient()),
                  engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    manager.attach_weixin(agent, "offline-account", "trusted-owner")
    owner = manager._weixin_owner_key
    for task_id, row_source in (
        ("cafe0011", f"weixin:{owner}:old"),
        ("cafe0022", "weixin:another-owner:old"),
        ("cafe0033", None),
    ):
        session = seed(store, task_id, "公开报告", "文件名 alpha.md", source_key=row_source)
        session = session.model_copy(update={"user_context": {"reply_channel": "weixin"}})
        store.settle(task_id, task_id + "-fixture", session, "completed")
    deadline = datetime(2000, 1, 1, tzinfo=UTC)
    context = IntentSession(user_context={"reply_channel": "weixin"})
    with sqlite3.connect(":memory:") as conn:
        conn.row_factory = sqlite3.Row
        source = conn.execute("SELECT 'new-message' AS message_id, 3 AS id").fetchone()
        rows = manager.historical_candidates(context, source, deadline)
        assert [row["task_id"] for row in rows] == ["cafe0011"]
        assert not manager.historical_candidates(IntentSession(), None, deadline)
        assert not manager.historical_candidates(context, None, deadline)
    await manager.close()
    store.close()


async def test_pending_approval_and_closed_tasks_are_not_historical_candidates(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "Alpha 报告", "alpha.md")
    seed(store, "cafe0022", "Beta 报告", "beta.md")
    with store.db:
        store.db.execute("UPDATE task_turns SET state='waiting_approval' WHERE task_id='cafe0011'")
        store.db.execute("UPDATE tasks SET closed=1 WHERE task_id='cafe0022'")
    model = FakeModelClient()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    try:
        assert not manager.historical_candidates(IntentSession(), None, datetime(2000, 1, 1, tzinfo=UTC))
        assert not model.requests
    finally:
        await manager.close()
        store.close()

@pytest.mark.parametrize("implicit", (False, True, "result"))
async def test_recovered_action_still_pauses_for_fresh_approval(tmp_path, monkeypatch, implicit):
    from dynamic_graph import (
        DynamicGraphEngine,
        EngineConfig,
        ExecutionPolicy,
        GraphSpec,
        ModelBindings,
        ToolDefinition,
    )
    from intent_helpers import ClarityAwareModel

    store = TaskStore(tmp_path / "tasks")
    seed(store, "cafe0011", "公开报告", "已交付 PassageIndex 的设计说明 alpha.md。")
    with store.db:
        store.db.execute("UPDATE task_turns SET approved_id='an-old-approval' WHERE task_id='cafe0011'")
    called = []
    text_schema = {"type": "string"}
    input_schema = {
        "type": "object", "properties": {"name": text_schema}, "required": ["name"],
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object", "properties": {"answer": text_schema}, "required": ["answer"],
        "additionalProperties": False,
    }

    async def handle(data, context):
        called.append(data)
        return {"answer": "不得在批准前调用"}

    if implicit == "result":
        monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
        ownership_decision = {**ownership(1, (1,), direct=False), "history_basis": "result",
                              "history_connections": [{
                                  "answer_index": 1,
                                  "input_quote": "PassageIndex 设计说明",
                                  "prior_quote": "已交付 PassageIndex 的设计说明 alpha.md。",
                              }]}
    else:
        ownership_decision = ownership(1, (1,), direct=False) if implicit else route(direct=False)
    model = ClarityAwareModel([
        ownership_decision,
        {"decision": {"outcome": "ready", "goal": {
            "objective": "修改 alpha.md", "inputs": {"name": "alpha.md"},
            "success_criteria": ["修改标题"], "input_schema": input_schema, "output_schema": output_schema,
        }}},
    ])
    models = ModelBindings(FakeModelClient(), FakeModelClient())
    engine = DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path / "runs"), models=models)
    engine.register_tool(ToolDefinition(
        "demo.edit_document", "1.0.0", "Fixture write", input_schema, output_schema, handle, read_only=False,
    ))
    policy = ExecutionPolicy(allowed_tools=["demo.edit_document@1.0.0"],
                             allowed_side_effect_tools=["demo.edit_document@1.0.0"])
    graph = GraphSpec.model_validate({
        "dsl_version": "1.0",
        "state_fields": {"answer": {"value_schema": text_schema, "update_schema": text_schema,
                                    "initial": {"literal": ""},
                                    "reducer": {"name": "builtin.replace", "version": "1.0.0"}}},
        "nodes": [{"id": "edit", "kind": "tool",
                   "capability": {"name": "demo.edit_document", "version": "1.0.0"},
                   "input_schema": input_schema, "output_schema": output_schema,
                   "input_bindings": {"name": {"source": "input", "pointer": "/name"}}, "depends_on": [],
                   "writes": [{"field": "answer", "output_pointer": "/answer"}]}],
        "outputs": {"answer": {"source": "state", "field": "answer", "pointer": ""}},
    })
    agent = Karen(intent=IntentRecognizer(model), engine=engine,
                  link_run=store.link_run, approved_call=store.approved_call)
    run_goal = agent._run_goal

    async def execute(session, _policy, token, task_id, turn_id, trace_id, workflow=None):
        return await run_goal(session, policy, token, task_id, turn_id, trace_id, workflow, graph_spec=graph)

    monkeypatch.setattr(agent, "_run_goal", execute)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        text = "请把 PassageIndex 设计说明的标题改得更清楚" if implicit else "请修改上次的 alpha.md，把标题改得更清楚"
        await ui.accept_input(text)
        await manager.drain()
        assert ui.submitted_task_id == "cafe0011"
        assert manager.tasks["cafe0011"].state == "waiting_approval"
        assert not called
        latest = list(store.history("cafe0011"))[-1]
        assert latest["approved_id"] is None and latest["turn_id"] != "cafe0011-fixture"
    finally:
        await manager.close()
        store.close()



def ownership(owner=None, indices=(), *, ambiguous=False, direct=True):
    return {
        **route(relation="continue" if owner else "new", index=None, direct=direct),
        "history_owner": owner, "history_ambiguous": ambiguous, "history_answer_indices": list(indices),
        "history_rejected_choice": 1 if owner is None and not ambiguous else None,
        "history_rejection": "different_scope" if owner is None and not ambiguous else None,
    }


def append_exchange(store, task_id, question, answer):
    session = store.session(task_id)
    no = list(store.history(task_id))[-1]["turn_no"] + 1
    turn_id = f"{task_id}-fixture-{no}"
    completed = session.model_copy(update={
        "reply": answer, "messages": (*session.messages, Message(role="user", content=question),
                                      Message(role="assistant", content=answer)),
    })
    store.enqueue(task_id, question, session, turn_id, question, datetime.now(UTC), no)
    store.start(turn_id)
    store.settle(task_id, turn_id, completed, "completed")


@pytest.mark.parametrize("text", (
    "庙底沟一期与二期间有如关联吗？",
    "庙底沟一期与二期有什么关联？",
    "三星堆一号坑与二号坑有什么关系？",
    "How do EmbeddingCache and PassageIndex work together?",
))
async def test_no_focus_routes_two_exchanges_to_original_task(tmp_path, text):
    if text.startswith("庙底沟"):
        one, two = "这一轮讲庙底沟类型和彩陶。", "后续讨论庙底沟二期文化。"
    elif text.startswith("三星堆"):
        one, two = "三星堆一号坑有这类器物。", "三星堆二号坑的记录还需核对。"
    else:
        one, two = "EmbeddingCache reuses vectors.", "PassageIndex finds document sections."
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "第一段", one)
    append_exchange(store, "cafe0011", "第二段", two)
    append_exchange(store, "cafe0011", "无关的上一轮", "这段不应该进入答案。")
    seed(store, "cafe0022", "不同项目", one + two, project="private")
    model = FakeModelClient([ownership(1, (1, 3)), reply("两段可结合比较。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        assert ui.focus is None
        await ui.accept_input(text)
        await manager.drain()
        assert ui.submitted_task_id == ui.focus == "cafe0011"
        assert len(manager.tasks) == 2
        row = list(store.history("cafe0011"))[-1]
        assert row["text"] == text and row["turn_no"] == 4 and row["state"] == "completed"
        assert manager.tasks["cafe0011"].turn.response == "两段可结合比较。"
        assert manager.tasks["cafe0022"].session is None
        assert len(model.requests) == 2
        slate = model.requests[0].input_data["historical_candidates"]
        assert len(slate) == 1
        assert [(item["answer_index"], item["answer"]) for item in slate[0]["exchanges"]] == [(1, one), (3, two)]
        answer_input = model.requests[1].input_data["messages"]
        assert [m["content"] for m in answer_input] == ["第一段", one, "第二段", two, text]
        assert len(store.session("cafe0011").messages) == 8
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("verdict", [ownership(), ownership(1, (99,)), ownership(2, (1,))])
async def test_overlap_or_invalid_anchor_does_not_merge(tmp_path, verdict):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "三星堆器物保存", "这是一份三星堆青铜器的保存记录。")
    fallback = [route(relation="new", index=None)] if verdict["history_owner"] is not None else []
    model = FakeModelClient([verdict, *fallback, reply("可以直接回答。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        assert await ui.accept_input("三星堆青铜器在博物馆如何陈列？") == "可以直接回答。"
        assert ui.submitted_task_id is None and len(manager.tasks) == 1
        assert [request.role for request in model.requests].count("intent_router") == 1 + len(fallback)
        assert list(store.history("cafe0011"))[-1]["turn_no"] == 1
        assert [m["content"] for m in model.requests[-1].input_data["messages"]] == [
            "三星堆青铜器在博物馆如何陈列？",
        ]
    finally:
        await manager.close()
        store.close()


async def test_two_plausible_implicit_owners_retain_raw_input_without_execution(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "同一术语的数据库方案", "入口使用 PassageIndex 再查 EmbeddingCache。")
    seed(store, "cafe0022", "同一术语的文档方案", "入口使用 PassageIndex 再查 EmbeddingCache。")
    model = FakeModelClient([ownership(ambiguous=True)])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        text = "How do PassageIndex and EmbeddingCache interact?"
        answer = await ui.accept_input(text)
        assert "/use cafe0011" in answer and "/use cafe0022" in answer
        assert ui.pending[0] == text and ui.historical_pending
        assert ui.submitted_task_id is None and len(model.requests) == 1
        assert all(list(store.history(x))[-1]["turn_no"] == 1 for x in manager.tasks)
    finally:
        await manager.close()
        store.close()


async def test_implicit_history_does_not_override_existing_chat(tmp_path):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "研究 PassageIndex", "旧版本只存储段落编号。")
    model = FakeModelClient([
        route(relation="new", index=None), reply("PassageIndex 和 EmbeddingCache 都属于这个新方案。"),
        {**ownership(), "recent_followup": "answer"}, reply("前者定位，后者复用向量。"),
    ])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        await ui.accept_input("简单解释两个检索模块。")
        assert await ui.accept_input("How do PassageIndex and EmbeddingCache work together?") == "前者定位，后者复用向量。"
        assert ui.submitted_task_id is None and list(store.history("cafe0011"))[-1]["turn_no"] == 1
        assert "新方案" in str(model.requests[2].input_data["recent_conversation"])
        assert [request.role for request in model.requests].count("intent_router") == 2
        assert "新方案" in str(model.requests[3].input_data["messages"])
    finally:
        await manager.close()
        store.close()



def test_coordinated_labels_surface_both_passages_despite_newer_mentions():
    from karen.task.historical import implicit_task_evidence, implicit_topic_cues

    turns = (
        "庙底沟二期的器物和地层另有一套资料。",
        "庙底沟类型与仰韶分期有关。",
        "庙底沟遗址参观路线有变。",
        "庙底沟遗址的馆藏情况。",
        "庙底沟遗址在地图上的位置。",
    )
    history = tuple(m for turn in turns for m in (
        Message(role="user", content="这一轮查了什么"), Message(role="assistant", content=turn),
    ))
    _, evidence = implicit_task_evidence(
        implicit_topic_cues("庙底沟一期与二期间有如关联吗？"),
        IntentSession(messages=history, reply=turns[-1]),
    )
    assert any("庙底沟二期" in e["answer"] for e in evidence)



@pytest.mark.parametrize("active_todos", (False, True))
async def test_real_console_recovers_owner_with_independent_weixin(tmp_path, monkeypatch, active_todos):
    import asyncio
    import json

    from dynamic_graph import ModelResponse
    from test_weixin_channel import Client, running

    from karen.channels.weixin import WeixinChannel, WeixinStore
    from karen.channels.weixin.api import API_URL
    from karen.channels.weixin.auth import Credentials
    from karen.intent.recognizer import ClarificationItem
    from karen.observability import Observer
    from karen.task.console import run_console

    class InspectableModel(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            if request.role == "intent_router":
                result = (ownership(1, (1,)) if "historical_candidates" in request.input_data
                          else route(relation="new", index=None))
            else:
                result = reply("承接旧研究中的陶器和聚落讨论。")
            return ModelResponse(result)

    async def idle(*args, **kwargs):
        await asyncio.Event().wait()

    task_store = TaskStore(tmp_path / "cli")
    topic_question = "仰韶文化中期有哪些阶段？"
    topic_answer = "仰韶文化中期的庙底沟类型有代表性的陶器和聚落。"
    seed(task_store, "cafe0011", topic_question, topic_answer)
    seed(task_store, "cafe0022", "其他项目的庙底沟一期遗址", "其他项目内容", project="other")
    for i in range(3):
        question = f"等待确认的独立业务 {i}"
        clarification = f"请补充其他业务的约束 {i}"
        session = IntentSession(
            messages=(Message(role="user", content=question), Message(role="assistant", content=clarification)),
            clarification_items=(ClarificationItem(question_id=f"q{i}", text=clarification, asked_after=1),),
        )
        task_id, turn_id = f"babe001{i}", f"waiting-{i}"
        task_store.enqueue(task_id, question, session, turn_id, question, datetime.now(UTC), 1)
        task_store.start(turn_id)
        task_store.settle(task_id, turn_id, session, "waiting")

    wx_tasks = TaskStore(tmp_path / "wx-tasks")
    seed(wx_tasks, "cafe0033", "微信中的庙底沟一期遗址", "微信独立账本专有内容")
    credentials = Credentials("test-token", "test-account", "test-owner", API_URL)
    wx_store = WeixinStore(tmp_path / "wx", credentials)
    model = InspectableModel()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    session = IntentSession(user_context={"cli_file_deliveries": True})
    terminal = TaskManager(agent, store=task_store)
    weixin = WeixinChannel(
        agent=Karen(intent=IntentRecognizer(FakeModelClient()), engine=SimpleNamespace(list_capabilities=lambda: [])),
        client=Client(), store=wx_store, credentials=credentials, initial_session=session,
        observer=Observer(), task_store=wx_tasks,
    )
    captured_todo = []
    advance = agent.advance

    async def record_advance(*args, **kwargs):
        captured_todo.append(kwargs.get("capture_todo", False))
        return await advance(*args, **kwargs)

    monkeypatch.setattr(agent, "advance", record_advance)
    lines = []
    question = "庙底沟一期遗址主要反映出仰韶文化中期的哪些特征？"
    inputs = iter((question,))

    async def read_input():
        text = next(inputs, None)
        if text is None:
            raise EOFError
        return text

    try:
        async with running(weixin):
            code = await run_console(
                terminal, session, read_input=read_input, display=lambda s, **k: lines.append(json.loads(s)),
                json_output=True, todos=SimpleNamespace(run=idle) if active_todos else None,
                discovery=SimpleNamespace(run=idle),
            )
        assert code == 0
        rows = list(task_store.history("cafe0011"))
        assert len(rows) == 2 and rows[-1]["text"] == question and rows[-1]["state"] == "completed"
        assert any(item["type"] == "task" and item["task_id"] == "cafe0011" for item in lines)
        assert captured_todo == [active_todos]
        assert len(terminal.tasks) == 5 and len(weixin.manager.tasks) == 1
        assert all(len(list(task_store.history(f"babe001{i}"))) == 1 for i in range(3))
        payload = model.requests[0].input_data
        assert len(payload["waiting_tasks"]) == 3
        assert [entry["title"] for entry in payload["historical_candidates"]] == [topic_question]
        assert "其他项目内容" not in str(payload) and "微信独立账本专有内容" not in str(payload)
    finally:
        await terminal.close()
        await weixin.manager.close()
        wx_store.close()
        wx_tasks.close()
        task_store.close()


async def test_cli_todo_marker_preserves_history_source_boundaries(tmp_path):
    from datetime import timedelta

    from karen.context.todos import TODO_USER_INPUT

    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "本项目已完成的任务", "仅终端")
    seed(store, "cafe0022", "别的项目", "另一个项目", project="other")
    agent = Karen(intent=IntentRecognizer(FakeModelClient()), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    session = IntentSession()
    after = datetime.now(UTC) - timedelta(days=1)
    try:
        ids = lambda source: [row["task_id"] for row in manager.historical_candidates(session, source, after)]
        assert ids(None) == ids(TODO_USER_INPUT) == ["cafe0011"]
        assert ids("unknown-source") == []
        assert manager.historical_candidates(IntentSession(user_context={"reply_channel": "weixin"}),
                                             TODO_USER_INPUT, after) == ()
        manager.attach_weixin(agent, "offline-account", "offline-owner")
        assert ids(None) == ids(TODO_USER_INPUT) == []
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("mode", ["on", "shadow"])
async def test_short_subject_passage_is_preserved_or_logged_without_double_classification(tmp_path, monkeypatch, mode):
    from karen.context.todos import TODO_USER_INPUT

    monkeypatch.setenv("KAREN_TASK_OWNERSHIP", mode)
    store = TaskStore(tmp_path)
    answer = "无关背景。" * 190 + "大司空、下王岗等地方类型仍有研究将其归在仰韶文化框架中。" + "其他背景。" * 190
    seed(store, "cafe0011", "中晚期区域分化", answer)
    for n in range(4):
        append_exchange(store, "cafe0011", f"仰韶文化第{n}份材料", "这里只提仰韶文化的大背景。")
    seed(store, "cafe0022", "内蒙古区域文化", "海生不浪的形成可能受大司空文化影响。")
    marker = ownership(1, (1,)) if mode == "on" else ownership()
    model = FakeModelClient([marker, reply("可以结合原文解释。")] if mode == "on" else [
        marker, reply("不自动归入。"),
    ])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    observed = []
    emit = manager.observer.emit

    def record(event, **kwargs):
        if event == "task.history_ownership_shadow":
            observed.append(kwargs["data"])
        return emit(event, **kwargs)

    monkeypatch.setattr(manager.observer, "emit", record)
    ui = TaskInteraction(manager, IntentSession())
    question = "大司空文化是属于仰韶文化吗？"
    try:
        await ui.accept_input(question, source=TODO_USER_INPUT)
        await manager.drain()
        if mode == "on":
            assert ui.submitted_task_id == "cafe0011"
            row = list(store.history("cafe0011"))[-1]
            assert row["turn_no"] == 6 and row["text"] == question and row["state"] == "completed"
            slate = model.requests[0].input_data["historical_candidates"]
            assert slate[0]["title"] == "中晚期区域分化"
            excerpt = next(e["answer"] for e in slate[0]["exchanges"] if e["answer_index"] == 1)
            assert "大司空、下王岗" in excerpt and len(excerpt.encode()) <= 640
            assert len(model.requests) == 2 and not observed
        else:
            assert ui.submitted_task_id is None and len(list(store.history("cafe0011"))) == 5
            assert len(model.requests) == 2
            event = observed[0]
            assert event["proposed"][0]["task_id"] == "cafe0011"
            assert 1 in event["proposed"][0]["answer_indices"]
            assert all(1 not in c["answer_indices"] for c in event["legacy"] if c["task_id"] == "cafe0011")
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize(("verdict", "outcome"), [
    (ownership(1, (3,)), "attach"),
    (ownership(1, (5,)), "independent"),
    (ownership(), "independent"),
    (ownership(ambiguous=True), "clarify"),
])
def test_ownership_decision_is_not_candidate_rank(verdict, outcome):
    from karen.intent.recognizer import HistoricalRoutingCandidate
    from karen.task.ownership import adjudicate

    selected = adjudicate(HistoricalRoutingCandidate.model_validate(verdict), [(90, {3}), (30, {1})])
    assert selected.outcome == outcome



@pytest.mark.parametrize("continue_waiting", [False, True])
async def test_single_router_call_with_candidate_and_waiting_task(tmp_path, continue_waiting):
    from karen.intent.recognizer import ClarificationItem
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "大目录分片", "目录分片需要持久化元数据。")
    q = "准备增设哪个工作负载？"
    session = IntentSession(
        messages=(Message(role="user", content="部署计划"), Message(role="assistant", content=q)),
        clarification_items=(ClarificationItem(question_id="w1", text=q, asked_after=1),),
    )
    store.enqueue("cafe0022", "部署计划", session, "test-waiting", "部署计划", datetime.now(UTC), 1)
    store.start("test-waiting")
    store.settle("cafe0022", "test-waiting", session, "waiting")
    decision = ownership()
    if continue_waiting:
        decision.update(task_relation="continue", handling="assess", conversation_answer=False,
                        input_types=["task_control"])
    model = FakeModelClient([decision] if continue_waiting else [decision, reply("作为独立问题回答。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    question = "大目录分片的工作负载。"
    try:
        text = await ui.accept_input(question)
        assert ui.submitted_task_id is None and len(manager.tasks) == 2
        assert [request.role for request in model.requests].count("intent_router") == 1
        assert model.requests[0].input_data["waiting_tasks"] == [{"title": "部署计划", "questions": [q]}]
        if continue_waiting:
            assert ui.pending[0] == question and ui.conversation_turn is None
        else:
            assert text == "作为独立问题回答。" and ui.pending is None
    finally:
        await manager.close()
        store.close()


async def test_single_router_call_submits_new_execution_without_old_context(tmp_path, monkeypatch):
    from karen import TaskTurn

    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "大目录分片历史", "旧资料只讨论大目录分片吞吐。")
    model = FakeModelClient([ownership(direct=False)])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    captured = []

    async def advance(session, text, **kwargs):
        captured.append((session, text, kwargs))
        return TaskTurn(session.model_copy(update={"reply": "已提交独立目标"}))

    monkeypatch.setattr(agent, "advance", advance)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    question = "请新建一份大目录分片市场调研计划"
    try:
        await ui.accept_input(question)
        await manager.drain()
        assert ui.submitted_task_id not in (None, "cafe0011")
        assert list(store.history(ui.submitted_task_id))[-1]["text"] == question
        assert len(captured) == 1 and captured[0][1] == question and captured[0][0].messages == ()
        assert captured[0][2]["routing"].handling == "assess"
        assert [request.role for request in model.requests] == ["intent_router"]
    finally:
        await manager.close()
        store.close()



async def test_scope_answers_new_angle_with_original_task_id(tmp_path):
    from karen.context.todos import TODO_USER_INPUT
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "仰韶到龙山的分期与承继", "这一轮比较仰韶晚期和龙山文化的区域发展与承继。")
    seed(store, "cafe0022", "新石器时代代表遗址", "城子崖是龙山遗址，以黑陶著名；本文按遗址列举。")
    model = FakeModelClient([{**ownership(1, (1,)), "history_basis": "scope"}, reply("代表器物是黑陶。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        text = "龙山文化典型的器物是什么？"
        await ui.accept_input(text, source=TODO_USER_INPUT)
        await manager.drain()
        assert ui.submitted_task_id == "cafe0011"
        assert list(store.history("cafe0011"))[-1]["text"] == text
        assert len(list(store.history("cafe0022"))) == 1
        assert sum(r.role == "intent_router" for r in model.requests) == 1
        assert "区域发展" in str(model.requests[-1].input_data["messages"])
        assert "城子崖" not in str(model.requests[-1].input_data["messages"])
    finally:
        await manager.close()
        store.close()


def test_scope_allows_evidence_lookup_as_question_without_inheriting_action():
    from karen.task.ownership import adjudicate
    from karen.intent.recognizer import HistoricalRoutingCandidate

    raw = {**ownership(1, (1,), direct=False), "history_basis": "scope",
           "input_types": ["question"]}
    result = adjudicate(HistoricalRoutingCandidate.model_validate(raw), [(1, {1})])
    assert result.outcome == "attach"
    assert result.answer_indices == (1,)


@pytest.mark.parametrize("params", [
    {"direct": False},
    {"direct": True, "conversation_answer": False},
])
def test_scope_basis_cannot_admit_non_conceptual_requests(params):
    from karen.task.ownership import adjudicate
    from karen.intent.recognizer import HistoricalRoutingCandidate
    direct = params["direct"]
    raw = {**ownership(1, (1,), direct=direct), "history_basis": "scope",
           **{k: v for k, v in params.items() if k != "direct"}}
    result = adjudicate(HistoricalRoutingCandidate.model_validate(raw), [(1, {1})])
    assert result.outcome == "independent"
    assert result.reason == "scope_requires_conceptual_question"



async def test_ownerless_router_compares_waiting_and_history_without_focus_only_rules():
    from karen.intent import prompts

    model = FakeModelClient([{**ownership(1, (1,)), "history_basis": "scope"},
                             route(relation="new", index=None)])
    intent = IntentRecognizer(model)
    waiting = [{"title": "安排预算", "questions": ["预算上限？"]}]
    d = await intent.classify_history(
        "在异步缓存里具体怎么做？",
        [{"choice": 1, "title": "学习异步缓存", "exchanges": [
            {"answer_index": 1, "question": "异步缓存是什么？", "answer": "用途及设计边界。"}]}],
        (), waiting,
    )
    assert d.history_owner == 1
    req = model.requests[0]
    assert req.input_data["waiting_tasks"] == waiting
    assert "不得 continue/cancel" not in req.system_instruction
    assert prompts.UNASSIGNED_INPUT_ROUTING_INSTRUCTION not in req.task_instruction
    assert prompts.OWNERLESS_CHOICE_INSTRUCTION in req.task_instruction
    await intent.classify(IntentSession(), "我想改预算方案", waiting_tasks=waiting)
    assert prompts.ROUTING_CURRENT_TASK_RULES in model.requests[1].system_instruction
    assert prompts.UNASSIGNED_INPUT_ROUTING_INSTRUCTION in model.requests[1].task_instruction



@pytest.mark.parametrize("rejection,choice", [(None, None), ("different_scope", 3), ("insufficient_evidence", 1)])
async def test_unverified_rejection_retains_question_without_second_router(tmp_path, rejection, choice):
    store = TaskStore(tmp_path)
    seed(store, "cafe0011", "学习目录分片", "目录分片需要定义父目录和目录项范围。")
    decision = {**ownership(), "history_rejected_choice": choice, "history_rejection": rejection}
    model = FakeModelClient([decision])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    question = "目录分片有哪些模式？"
    try:
        answer = await ui.accept_input(question)
        assert "/use cafe0011" in answer
        assert ui.pending[0] == question and ui.submitted_task_id is None
        assert len(model.requests) == 1
        assert len(list(store.history("cafe0011"))) == 1
    finally:
        await manager.close()
        store.close()


async def test_no_candidates_uses_ownerless_rules_when_waiting(tmp_path):
    from karen.intent.recognizer import ClarificationItem
    store = TaskStore(tmp_path)
    q = "预算上限是多少？"
    session = IntentSession(
        messages=(Message(role="user", content="制定预算"), Message(role="assistant", content=q)),
        clarification_items=(ClarificationItem(question_id="fake", text=q, asked_after=1),))
    store.enqueue("cafe0022", "预算", session, "waiting-id", "制定预算", datetime.now(UTC), 1)
    store.start("waiting-id")
    store.settle("cafe0022", "waiting-id", session, "waiting")
    model = FakeModelClient([{"input_types":["task_control"], "handling":"assess",
                              "task_relation":"continue", "reason":"回答预算上限"}])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        await ui.accept_input("预算上限是三千元。")
        assert ui.pending[0] == "预算上限是三千元。" and ui.submitted_task_id is None
        assert len(model.requests) == 1
        req = model.requests[0]
        assert "不得 continue/cancel" not in req.system_instruction
        assert "这是无焦点时唯一的归属规则" in req.task_instruction
        assert req.input_data["waiting_tasks"][0]["questions"] == [q]
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("with_match", [True, False])
@pytest.mark.parametrize("waiting", [True, False])
async def test_discussion_recap_reads_memory_and_recent_chat_without_choosing_task(tmp_path, with_match, waiting):
    from contextlib import asynccontextmanager
    from karen.context.contracts import History, RecallResult
    from karen.intent.recognizer import ClarificationItem

    store = TaskStore(tmp_path)
    if with_match:
        seed(store, "cafe0011", "常见存储系统的缓存配置", "我们讨论过如何给 Ceph 配置缓存。")
    seed(store, "cafe0022", "新石器时代遗址", "我们讨论过遗址和出土陶器。")
    if waiting:
        session = IntentSession(
            clarification_items=(ClarificationItem(question_id="q1", text="预算是多少？", asked_after=1),),
            messages=(Message(role="user", content="安排预算"), Message(role="assistant", content="预算是多少？")),
        )
        store.enqueue("cafe0033", "安排预算", session, "wait-review", "安排预算", datetime.now(UTC), 1)
        store.start("wait-review")
        store.settle("cafe0033", "wait-review", session, "waiting")
    decision = dict(input_types=["question"], handling="assess", task_relation="new",
                    conversation_answer=False, discussion_review=True, reason="跨轮回顾")
    if with_match:
        decision.update(history_owner=None, history_ambiguous=False, history_answer_indices=[])
    model = FakeModelClient([decision, reply("讨论过缓存配置、故障恢复和存储扩容。")])
    recall_queries = []
    captured = []
    @asynccontextmanager
    async def foreground():
        yield
    async def recall(query):
        recall_queries.append(query)
        return RecallResult(status="ok", history=History(status="selected", messages=[
            {"role": "user", "content": "Ceph 存储怎么扩容？"},
            {"role": "assistant", "content": "调整 OSD 的容量。"},
        ]))
    memory = SimpleNamespace(recall=recall, foreground=foreground, finish_request=lambda *_: None,
                             submit=lambda event, **kw: captured.append(event))
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(), memory=memory)
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.conversation = ui.conversation.model_copy(update={"messages": (
        Message(role="user", content="Ceph 故障后如何恢复？"),
        Message(role="assistant", content="我们对比了副本与纠删码恢复。"),
        Message(role="user", content="它对带宽有什么要求？"),
        Message(role="assistant", content="恢复流量和正常流量要区分。"),
    )})
    try:
        size = len(manager.tasks)
        answer = await ui.accept_input("我们讨论过关于Ceph的哪些方面的问题？")
        assert answer == "讨论过缓存配置、故障恢复和存储扩容。"
        assert ui.pending is None and ui.submitted_task_id is None and len(manager.tasks) == size
        assert [r.role for r in model.requests] == ["intent_router", "intent_response"]
        assert len(recall_queries) == 1 and "纠删码" in str(recall_queries[0].current_task_messages)
        response_input = model.requests[-1].input_data
        assert "存储怎么扩容" in str(response_input)
        assert "纠删码" in str(response_input)
        assert "新石器" not in str(model.requests[0].input_data)
        if with_match:
            assert [e["task_id"] for e in response_input["discussion_sources"]] == ["cafe0011"]
        else:
            assert "discussion_sources" not in response_input
        assert [e.event_type for e in captured] == ["user_message", "assistant_message"]
    finally:
        await manager.close()
        store.close()
