"""A focused task can use direct answers or planning without losing its history."""
from types import SimpleNamespace

from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import InputRouting, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore

EXCHANGES = (
    ("仰韶文化之后进入了什么时期？", "龙山时代。各地区的考古学文化和分期不同。"),
    ("列出这方面的公开论文。", "论文 A 和论文 B。"),
    ("请下载能下载的论文。", "只下载了论文 A。"),
)
QUESTION = "中原龙山文化和山东龙山文化是同一种文化吗？"
ANSWER = "龙山时代是时间概念，中原与山东的龙山文化不能直接等同。"


def route(relation, *, direct=True, index=None):
    return {
        "input_types": ["question"] if direct else ["task_request"],
        "handling": "respond" if direct else "assess",
        "task_relation": relation,
        "reason": "followup fixture",
        "conversation_answer": direct,
        **({"task_answer_index": index} if index is not None else {}),
    }


def reply(text):
    return {"decision": {"outcome": "reply", "answer": text}}


async def focused(model, tmp_path):
    store = TaskStore(tmp_path)
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    initial = IntentSession()
    ui = TaskInteraction(manager, initial)
    task = manager.submit("研究仰韶文化及后续分期", initial, routing=InputRouting.model_validate(route("new")))
    await manager.drain()
    task.session = initial.model_copy(update={
        "messages": tuple(Message(role=role, content=text) for pair in EXCHANGES
                          for role, text in zip(("user", "assistant"), pair)),
        "reply": EXCHANGES[-1][1],
    })
    ui.focus = task.task_id
    return store, manager, task, ui


async def test_older_followup_keeps_task_and_only_sends_selected_pair(tmp_path):
    model = FakeModelClient([reply("fixture"), route("continue", index=1), reply(ANSWER)])
    store, manager, task, ui = await focused(model, tmp_path)
    try:
        await ui.accept_input(QUESTION)
        await manager.drain()
        assert ui.submitted_task_id == task.task_id and len(manager.tasks) == 1
        assert task.turn.response == ANSWER and task.turn.result is None
        assert [m.content for m in task.session.messages] == [
            *(text for pair in EXCHANGES for text in pair), QUESTION, ANSWER,
        ]
        assert list(store.history(task.task_id))[-1]["state"] == "completed"
        routed, answer = model.requests[-2:]
        pending = routed.input_data["pending_task"]
        assert pending["candidate_answer_indices"][0] == 1
        assert [m["content"] for m in answer.input_data["messages"]] == [*EXCHANGES[0], QUESTION]
    finally:
        await manager.close()
        store.close()

async def test_same_subject_independent_question_stays_out_of_task(tmp_path):
    model = FakeModelClient([reply("fixture"), route("new"), reply("仰韶彩陶有多种纹样。")])
    store, manager, task, ui = await focused(model, tmp_path)
    try:
        assert await ui.accept_input("仰韶彩陶通常有哪些纹样？") == "仰韶彩陶有多种纹样。"
        assert ui.submitted_task_id is None and len(manager.tasks) == 1
        assert task.turn_count == 1
        assert len(model.requests[-1].input_data["messages"]) == 1
    finally:
        await manager.close()
        store.close()


async def test_action_on_earlier_paper_list_reaches_the_execution_path(tmp_path, monkeypatch):
    from intent_helpers import ClarityAwareModel

    objective = "尝试下载论文 A 和论文 B 的公开 PDF"
    model = ClarityAwareModel([
        reply("fixture"), route("continue", direct=False, index=3),
        {"decision": {"outcome": "ready", "goal": {
            "objective": objective, "success_criteria": ["只保存公开可取得的 PDF"],
        }}},
    ])
    store, manager, task, ui = await focused(model, tmp_path)
    planned = []

    async def capture_execution(session, policy, token, task_id, turn_id, trace_id, workflow=None):
        planned.append((task_id, session.goal))
        raise AssertionError("execution boundary reached; no network or file operation in this test")

    monkeypatch.setattr(manager.agent, "_run_goal", capture_execution)
    question = "把之前清单里的两篇论文 PDF 都试着下载一下"
    try:
        await ui.accept_input(question)
        await manager.drain()
        assert ui.submitted_task_id == task.task_id
        assert len(planned) == 1
        task_id, goal = planned[0]
        assert task_id == task.task_id and goal.objective == objective
        assert [m["content"] for m in goal.context["conversation"]] == [*EXCHANGES[1], question]
        assert len([req for req in model.requests if req.role == "intent_router"]) == 1
    finally:
        await manager.close()
        store.close()


async def test_invalid_anchor_cannot_select_outside_task_history(tmp_path):
    model = FakeModelClient([reply("fixture"), route("continue", index=99), reply(ANSWER)])
    store, manager, task, ui = await focused(model, tmp_path)
    try:
        await ui.accept_input(QUESTION)
        await manager.drain()
        assert task.turn.response == ANSWER and ui.submitted_task_id == task.task_id
        assert len(model.requests[-1].input_data["messages"]) == 7
        assert task.session.routing.task_answer_index is None
    finally:
        await manager.close()
        store.close()


async def test_explicit_use_wins_over_independent_route(tmp_path):
    model = FakeModelClient([reply("fixture"), route("new"), reply(ANSWER)])
    store, manager, task, ui = await focused(model, tmp_path)
    try:
        await ui.accept_input(f"/use {task.task_id}")
        await ui.accept_input(QUESTION)
        await manager.drain()
        assert ui.submitted_task_id == task.task_id and task.turn.response == ANSWER
        assert len(manager.tasks) == 1
    finally:
        await manager.close()
        store.close()


async def test_scoped_research_question_reuses_task_without_forcing_a_direct_answer(tmp_path, monkeypatch):
    from intent_helpers import ClarityAwareModel
    from karen.intent.prompts import TASK_OWNERSHIP_SCOPE_RULES

    scope_route = {**route("continue", direct=False, index=1), "input_types": ["question"]}
    objective = "核实龙山晚期各区域分期研究的主要争论"
    question = "龙山晚期各区域分期研究的主要争论有哪些？"
    model = ClarityAwareModel([
        reply("fixture"), scope_route,
        {"decision": {"outcome": "ready", "goal": {
            "objective": objective, "success_criteria": ["可核对出处"],
        }}},
    ])
    store, manager, task, ui = await focused(model, tmp_path)
    planned = []

    async def capture_execution(session, policy, token, task_id, turn_id, trace_id, workflow=None):
        planned.append((task_id, session.goal))
        raise AssertionError("execution boundary reached without external side effects")

    monkeypatch.setattr(manager.agent, "_run_goal", capture_execution)
    try:
        await ui.accept_input(question)
        await manager.drain()
        assert ui.submitted_task_id == task.task_id and len(manager.tasks) == 1
        assert list(store.history(task.task_id))[-1]["text"] == question
        routers = [r for r in model.requests if r.role == "intent_router"]
        assert len(routers) == 1
        assert TASK_OWNERSHIP_SCOPE_RULES in routers[0].system_instruction
        assert planned[0][0] == task.task_id and planned[0][1].objective == objective
    finally:
        await manager.close()
        store.close()
