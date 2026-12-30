"""An operation on a produced result is not an independent subject."""
from types import SimpleNamespace

import pytest

from dynamic_graph import FakeModelClient
from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import GroundedOwnershipCandidate, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.ownership_decision import Candidate, decide
from karen.task.storage import TaskStore
from test_historical_task_routing import ownership, seed

Q = "帮我用浏览器打开"
OLD_Q = "查找甲研究者的报道"
ANSWER = "访谈 https://example.org/interview；工作照片 https://example.org/photos"
OLD_ID = "feed0001"


def result_quote(quote=ANSWER, **overrides):
    return {**ownership(1, (1,), direct=False), "history_basis": "result",
            "history_connections": [{"answer_index": 1, "input_quote": Q, "prior_quote": quote}],
            **overrides}


@pytest.mark.parametrize("quote,overrides,expected", [
    (ANSWER, {}, "attach"),
    (OLD_Q, {}, "clarify"),
    ("https://example.org/invented", {}, "clarify"),
    (ANSWER, {"history_basis": "scope"}, "independent"),
    (ANSWER, {"input_types": ["question"], "handling": "respond", "conversation_answer": True}, "clarify"),
    (ANSWER, {"schedule_reminder": True}, "independent"),
    (ANSWER, {"weixin_message": "send"}, "independent"),
])
def test_result_binding_is_verified_and_not_authorization(quote, overrides, expected):
    source = Candidate(OLD_ID, 0, ({"answer_index": 1, "question": OLD_Q, "answer": ANSWER},),
                       (Message(role="user", content=OLD_Q), Message(role="assistant", content=ANSWER)))
    decision = GroundedOwnershipCandidate.model_validate(result_quote(quote, **overrides))
    assert decide(decision, Q, [source]).outcome == expected


async def test_result_operation_enters_original_task_with_exact_context_once(tmp_path, monkeypatch):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    seed(store, OLD_ID, OLD_Q, ANSWER)
    seed(store, "feed0002", "用浏览器打开本地榜单", "已打开 /tmp/rank.html。")
    model = FakeModelClient([result_quote()])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = OLD_ID
    # A previous direct exchange is retained for chat, but is no longer the
    # immediately preceding conversational reply once a task has intervened.
    ui.conversation = IntentSession(messages=(
        Message(role="user", content="旧的聊天结果"),
        Message(role="assistant", content="https://example.org/stale"),
    ))
    seen = []

    async def advance(session, text, **kwargs):
        routing = kwargs["routing"]
        seen.append((text, routing.handling, routing.task_relation, routing.task_answer_index,
                     [m.content for m in session.messages]))
        # Simulate an ordinary downstream clarification; no browser launched.
        return SimpleNamespace(result=None, response="请选择一篇报道", session=session,
                               trace_id=None, deliverables=())

    monkeypatch.setattr(agent, "advance", advance)
    try:
        await ui.accept_input(Q)
        await manager.drain()
        assert ui.submitted_task_id == OLD_ID
        assert len(manager.tasks) == 2
        assert seen == [(Q, "assess", "continue", 1, [OLD_Q, ANSWER])]
        assert len(model.requests) == 1
        assert model.requests[0].input_data["recent_conversation"] == []
        assert list(store.history(OLD_ID))[-1]["text"] == Q
        assert list(store.history("feed0002"))[-1]["text"] == "用浏览器打开本地榜单"
    finally:
        await manager.close()
        store.close()
