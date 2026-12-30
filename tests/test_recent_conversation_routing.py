from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import ClarificationItem, UnassignedRoutingCandidate
from karen.message import messages
from karen.task import TaskInteraction, TaskManager
from karen.task.manager import ManagedTask

FIRST = "主流光刻机的分辨率一般是多少？"
DETAIL = "和数值孔径有关。" + "这是上一轮的测试材料。" * 140


def decision(followup=None, *, answer=True, waiting=False):
    return dict(
        handling="respond" if answer else "assess",
        task_relation="continue" if waiting else "new",
        input_types=["question"] if answer else (["task_control"] if waiting else ["task_request"]),
        reason="test", conversation_answer=answer,
        **({"recent_followup": followup} if followup else {}),
    )


def response(text):
    return {"decision": {"outcome": "reply", "answer": text}}


def setup(model):
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    manager = TaskManager(agent)
    initial = IntentSession()
    for uid, title, question in (
        ("aabbccdd", "查某公司季度报告", "请问哪一个季度？"),
        ("eeff0011", "发通知", "请确认通知正文。"),
    ):
        manager.tasks[uid] = ManagedTask(
            uid, initial.new_request().model_copy(update={
                "clarification_items": (ClarificationItem(question_id="q1", text=question, asked_after=0),),
            }), title=title, state="waiting",
        )
    return TaskInteraction(manager, initial), agent, manager


@pytest.mark.parametrize("followup", ["answer", "none"])
async def test_lightweight_answer_only_receives_related_pair(followup):
    model = FakeModelClient([decision(), response(DETAIL),
                             decision(followup), response("本轮回答")])
    ui, _, manager = setup(model)
    try:
        assert await ui.accept_input(FIRST) == DETAIL
        assert await ui.accept_input("再举个例子？" if followup == "answer" else "什么是哈希表？") == "本轮回答"
        assert len(model.requests) == 4 and len(manager.tasks) == 2
        routed = model.requests[2].input_data
        assert routed["pending_task"] is None and len(routed["waiting_tasks"]) == 2
        assert [m["role"] for m in routed["recent_conversation"]] == ["user", "assistant"]
        assert all(len(m["content"].encode()) <= 768 for m in routed["recent_conversation"])
        reply_messages = model.requests[3].input_data["messages"]
        assert len(reply_messages) == (3 if followup == "answer" else 1)
        if followup == "answer":
            assert reply_messages[1]["content"] == DETAIL
        assert ui.submitted_task_id is None and ui.pending is None
    finally:
        await manager.close()


@pytest.mark.parametrize("followup,query", [("lookup", "联网搜索再确认下这个问题"), ("action", "把刚才的回答整理成文件")])
async def test_explicit_lookup_seeds_new_task_without_touching_waiting_tasks(monkeypatch, followup, query):
    model = FakeModelClient([decision(), response(DETAIL), decision(followup, answer=False)])
    ui, agent, manager = setup(model)
    received = []

    original = agent.advance

    async def advance(session, text, **kwargs):
        if not kwargs.get("task_id"):
            return await original(session, text, **kwargs)
        prepared = agent.intent.prepare_session(session, kwargs["routing"])
        received.append((text, [m.content for m in prepared.messages]))
        return SimpleNamespace(result=None, response="核对完成", session=prepared,
                               trace_id=None, deliverables=())

    monkeypatch.setattr(agent, "advance", advance)
    try:
        assert await ui.accept_input(FIRST) == DETAIL
        notice = await ui.accept_input(query)
        assert ui.submitted_task_id and ui.submitted_task_id in notice
        await manager.drain()
        assert received == [(query, [FIRST, DETAIL])]
        assert len(model.requests) == 3 and len(manager.tasks) == 3
        assert ui.submitted_task_id not in {"aabbccdd", "eeff0011"}
        assert all(manager.tasks[k].state == "waiting" for k in ("aabbccdd", "eeff0011"))
        assert ui.pending is None
    finally:
        await manager.close()


async def test_ambiguous_pending_preserves_attribution_and_command_priority():
    model = FakeModelClient([decision(), response(DETAIL), decision("none", answer=False, waiting=True)])
    ui, _, manager = setup(model)
    try:
        await ui.accept_input(FIRST)
        assert await ui.accept_input("就用第二个") == messages.TASK_SELECT_OWNER
        assert len(manager.tasks) == 2 and len(model.requests) == 3
        assert ui.pending[0] == "就用第二个"
        await ui.accept_input("/use aabbccdd")
        assert ui.submitted_task_id == "aabbccdd"
        assert len(model.requests) == 3
    finally:
        await manager.close()


@pytest.mark.parametrize("followup", ["lookup", "action"])
def test_lookup_never_encodes_send_or_reminder_intent(followup):
    raw = decision(followup, answer=False)
    for field, value in (("weixin_message", "hello"), ("schedule_reminder", True)):
        with pytest.raises(ValueError):
            UnassignedRoutingCandidate.model_validate({**raw, field: value})
