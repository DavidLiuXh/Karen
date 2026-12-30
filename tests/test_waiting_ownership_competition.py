"""Pending questions compete on concrete evidence, not their mere presence."""
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen, TaskTurn
from karen.intent.recognizer import ClarificationItem, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_historical_task_routing import ownership, seed

FOCUS = "cafe0011"
WAITING = "cafe0022"
QUESTION = "请提供要处理的具体对象：网址、本地文件路径或页面名称。"
ANSWER = "两份可查阅的报道：甲 https://example.com/a#image；乙 https://example.org/b#image。"
REQUEST = "打开它们"


def seed_waiting(store, task_id, title, question):
    session = IntentSession(
        messages=(Message(role="user", content=title), Message(role="assistant", content=question)),
        clarification_items=(ClarificationItem(question_id="w1", text=question, asked_after=1),),
    )
    turn_id = task_id + "-waiting"
    store.enqueue(task_id, title, session, turn_id, title, datetime.now(UTC), 1)
    store.start(turn_id)
    store.settle(task_id, turn_id, session, "waiting")


def result_decision(text=REQUEST, answer=ANSWER):
    return {**ownership(1, (1,), direct=False), "history_basis":"result",
            "history_connections":[{"answer_index":1,"input_quote":text,"prior_quote":answer}],
            "waiting_connection":None}


def waiting_decision(text, question=QUESTION):
    return {**ownership(direct=False), "task_relation":"continue", "input_types":["task_control"],
            "history_connections":[], "history_rejection":"different_object",
            "waiting_connection":{"choice":1,"question_quote":question,"input_quote":text}}


@pytest.mark.parametrize("case", ["current", "unsubstantiated_waiting_repair", "two_real_connections",
                                  "actual_waiting", "fabricated_waiting_repair", "invalid_twice"])
async def test_pending_and_result_compared_before_admission(tmp_path, monkeypatch, case):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    seed(store, FOCUS, "找两份可查阅的报道", ANSWER)
    seed_waiting(store, WAITING, "帮我用浏览器打开", QUESTION)
    current = REQUEST if case != "actual_waiting" else "是这个网址：https://example.net/new"
    reply = result_decision()
    raw = waiting_decision(current)
    if case == "current":
        decisions = [reply]
    elif case == "unsubstantiated_waiting_repair":
        raw.pop("waiting_connection")
        decisions = [raw, reply]
    elif case == "fabricated_waiting_repair":
        raw["waiting_connection"]["question_quote"] = "并不存在的问题"
        decisions = [raw, reply]
    elif case == "invalid_twice":
        raw.pop("waiting_connection")
        decisions = [raw, raw]
    elif case == "two_real_connections":
        decisions = [{**reply, "waiting_connection":raw["waiting_connection"]}]
    else:
        decisions = [raw]
    model = FakeModelClient(decisions)
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = FOCUS
    seen = []

    async def advance(session, text, **kwargs):
        seen.append((text, kwargs["routing"].task_answer_index, [m.content for m in session.messages]))
        return TaskTurn(session.model_copy(update={"reply":"模拟回执"}))

    monkeypatch.setattr(agent, "advance", advance)
    try:
        message = await ui.accept_input(current)
        await manager.drain()
        assert model.requests[0].input_data["waiting_tasks"] == [
            {"title":"帮我用浏览器打开","questions":[QUESTION],"choice":1}]
        assert model.requests[0].input_data["focused_choice"] == 1
        assert len(model.requests) == len(decisions)
        assert len(manager.tasks) == 2
        if case == "invalid_twice":
            assert ui.pending and ui.pending[0] == REQUEST and not seen
            assert ui.submitted_task_id is None
        elif case in {"actual_waiting", "two_real_connections"}:
            assert ui.pending and not seen
            assert "/use "+WAITING in message
            if case == "two_real_connections":
                assert "/use "+FOCUS in message
        else:
            assert ui.submitted_task_id == FOCUS and ui.pending is None
            assert seen == [(REQUEST,1,["找两份可查阅的报道",ANSWER])]
        assert len(list(store.history(WAITING))) == 1
        assert manager.tasks[WAITING].state == "waiting"
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("current,old_action,wait_question,subtitle,prior_answer", [
    ("打开它们", "帮我用浏览器打开", "请提供要用浏览器打开的具体对象：网址、本地文件路径或页面名称。",
     "找两位研究者的照片报道", ANSWER),
    ("下载它们", "下载论文", "请明确要下载的具体论文名称或链接。",
     "找相关论文", "论文甲 https://example.com/paper.pdf；论文乙 https://example.org/paper.pdf。"),
    ("把它们整理成表格", "整理成表格", "请提供需要整理的文件或数据。",
     "列出三次基准结果", "三次时延分别为 12ms、18ms 和 17ms。"),
    ("Open them", "Open something", "Which URLs or local files should I open?",
     "Find two project reports", "Reports: https://example.com/a and https://example.org/b."),
    ("把第二个保存下来", "保存文件", "请提供要保存的内容和文件名。",
     "整理两条数据", "第一条记录：Alpha=12；第二条记录：Beta=18。"),
])
async def test_live_waiting_does_not_steal_current_result(tmp_path, monkeypatch, current, old_action,
                                                           wait_question, subtitle, prior_answer):
    import os
    if os.getenv("KAREN_WAITING_LIVE") != "1":
        pytest.skip("opt-in real router")
    from karen.model.models import deepseek_client

    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    seed(store, FOCUS, subtitle, prior_answer)
    seed_waiting(store, WAITING, old_action, wait_question)
    backend = deepseek_client()

    class Live(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            result = await backend.generate(request)
            print("ROUTE", current, result.payload, flush=True)
            return result

    model = Live()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = FOCUS
    seen = []

    async def advance(session, text, **kwargs):
        seen.append((text, kwargs["routing"].task_answer_index, [m.content for m in session.messages]))
        return TaskTurn(session.model_copy(update={"reply":"Synthetic acceptance; no file or browser operation."}))
    monkeypatch.setattr(agent, "advance", advance)
    try:
        await ui.accept_input(current)
        await manager.drain()
        assert len(model.requests) == 1
        assert ui.submitted_task_id == FOCUS and ui.pending is None
        assert seen == [(current, 1, [subtitle, prior_answer])]
        assert manager.tasks[WAITING].state == "waiting"
        assert len(list(store.history(WAITING))) == 1
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("focus_present", [True, False])
async def test_live_concrete_pending_answer_still_held(tmp_path, monkeypatch, focus_present):
    import os
    if os.getenv("KAREN_WAITING_LIVE") != "1":
        pytest.skip("opt-in real router")
    from karen.model.models import deepseek_client

    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    seed(store, FOCUS, "研究项目甲的设计预算", "项目甲旧预算约为 8000 元。")
    seed_waiting(store, WAITING, "制定项目乙的新采购预算", "项目乙的新采购预算上限是多少？")
    backend = deepseek_client()

    class Live(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            result = await backend.generate(request)
            print("PENDING", result.payload, flush=True)
            return result

    model = Live()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    if focus_present:
        ui.focus = FOCUS
    try:
        current = "项目乙的采购预算上限是 3000 元"
        await ui.accept_input(current)
        await manager.drain()
        assert len(model.requests) == 1
        assert ui.pending is not None and ui.pending[0] == current
        assert ui.submitted_task_id is None
        assert len(manager.tasks) == 2 and manager.tasks[WAITING].state == "waiting"
    finally:
        await manager.close()
        store.close()
