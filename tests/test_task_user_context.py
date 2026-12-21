"""Owner proof selects answer pairs, not the scope of persistent user requirements."""

import pytest
from intent_helpers import ClarityAwareModel

from karen.intent.recognizer import (
    ClarificationItem,
    InputRouting,
    IntentRecognizer,
    IntentSession,
    Message,
)

OLDER = "这项研究始终只比较国内数据。"
REVISION = "更新统计口径：国内数据仅限有实测样本的省份。"
ANCHOR = "北河桥有哪些特征？"
ANCHOR_REPLY = "北河桥采用双层券拱。"
LATEST = "把北河桥与同类桥对照。"
NOISE = "未选中助手回复。" * 1500


def m(role, content):
    return Message(role=role, content=content)


def history():
    return (
        m("user", OLDER), m("assistant", NOISE),
        m("user", ANCHOR), m("assistant", ANCHOR_REPLY),
        m("user", REVISION), m("assistant", "了解，仍以国内实测数据为限。"),
    )


def routing(*, direct, historical=True):
    result = InputRouting(
        input_types=["question"], handling="respond" if direct else "assess",
        task_relation="continue", reason="Fixture task follow-up",
        conversation_answer=direct,
    )
    result._task_answer_index = 3
    if historical:
        result._historical_answer_indices = (3,)
    return result


@pytest.mark.parametrize("direct,historical", [(True, True), (True, False), (False, True), (False, False)])
async def test_constraints_reach_response_clarity_and_goal_without_replaying_other_answers(direct, historical):
    output = ({"decision": {"outcome": "reply", "answer": "按最新国内实测口径比较。"}}
              if direct else {"decision": {"outcome": "ready", "goal": {
                  "objective": "Compare the bridges", "success_criteria": ["Compare the relevant traits"],
              }}})
    model = ClarityAwareModel([output])
    recognizer = IntentRecognizer(model)
    finalized = await recognizer.advance(
        IntentSession(messages=history()), LATEST,
        routing=routing(direct=direct, historical=historical),
    )
    assert [r.role for r in model.requests] == (
        ["intent_response"] if direct else ["intent_clarity", "intent"]
    )
    expected = {
        "selected_message_indices": [2, 3, 6],
        "prior_user_messages": [
            {"message_index": 0, "content": OLDER},
            {"message_index": 4, "content": REVISION},
        ],
    }
    for request in model.requests:
        assert request.input_data["task_user_context"] == expected
        assert "最新更正" in request.system_instruction and "扩大授权" in request.system_instruction
        assert [entry["content"] for entry in request.input_data["messages"]] == [ANCHOR, ANCHOR_REPLY, LATEST]
        assert NOISE not in repr(request.input_data)
    if not direct:
        assert finalized.goal.context["task_user_context"] == expected
        assert "扩大授权" in finalized.goal.context["execution_instruction"]
        assert NOISE not in repr(finalized.goal.context)
    assert finalized.messages[:6] == history()


def test_unprojected_clarification_history_is_unchanged():
    session = IntentSession(
        messages=(*history(), m("user", LATEST)), routing=routing(direct=False),
        clarification_items=(ClarificationItem(question_id="q", text="哪条河？", asked_after=3),),
    )
    assert IntentRecognizer._turn_messages_and_context(session) == (session.messages, {})



async def test_validated_task_attachment_preserves_scope_in_durable_turn(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from test_historical_task_routing import append_exchange, ownership, seed

    from karen import Karen
    from karen.task import TaskInteraction, TaskManager
    from karen.task.storage import TaskStore

    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    task_id = "cafe0011"
    seed(store, task_id, OLDER, NOISE)
    append_exchange(store, task_id, ANCHOR, ANCHOR_REPLY)
    append_exchange(store, task_id, REVISION, "北河桥仍按国内实测口径比较。")
    proposal = {
        **ownership(1, (3,)),
        "history_basis": "direct",
        "history_connections": [{
            "answer_index": 3, "input_quote": "北河桥", "prior_quote": ANCHOR_REPLY,
        }],
    }
    model = ClarityAwareModel([proposal, {"decision": {"outcome": "reply", "answer": "按新口径对照。"}}])
    manager = TaskManager(
        Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: [])),
        store=store,
    )
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = task_id
    try:
        await ui.accept_input(LATEST)
        await manager.drain()
        assert ui.submitted_task_id == task_id
        assert [req.role for req in model.requests] == ["intent_router", "intent_response"]
        assert list(store.history(task_id))[-1]["state"] == "completed"
        sent = model.requests[-1].input_data
        assert [x["content"] for x in sent["task_user_context"]["prior_user_messages"]] == [OLDER, REVISION]
        assert [x["content"] for x in sent["messages"]] == [ANCHOR, ANCHOR_REPLY, LATEST]
    finally:
        await manager.close()
        store.close()
