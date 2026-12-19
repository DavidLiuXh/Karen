from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import GroundedOwnershipCandidate, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.ownership_decision import Candidate, decide
from karen.task.storage import TaskStore
from test_historical_task_routing import ownership, reply, seed

Q = "Qt 与 PySide 的回调差异是什么？"
Q0 = "PySide 的界面回调怎么设计？"
A0 = "PySide 封装 Qt 信号和槽；这在两者的回调设计中很重要。"
TID = "cafe0011"
BID = "cafe0022"

def proposal(*, index=1, current="Qt 与 PySide", old="PySide 封装 Qt 信号和槽"):
    return {**ownership(1, (index,)), "history_basis": "direct", "history_connections": [
        {"answer_index": index, "input_quote": current, "prior_quote": old}
    ]}

def candidate(*, answer=A0, shown=None):
    return Candidate(TID, 10, ({"answer_index": 1, "question": Q0, "answer": shown or answer},),
                     (Message(role="user", content=Q0), Message(role="assistant", content=answer)))

@pytest.mark.parametrize("overrides,source,expected", [
    ({}, candidate(), "attach"),
    ({"old":"借用另一任务的活动"}, candidate(), "clarify"),
    ({"old":"PySide 封装 Qt 信号和槽"}, candidate(shown="只展示 Qt 回调的结果。"), "clarify"),
    ({"old":"PySide 封装 Qt 信号和槽"}, candidate(answer="原始任务不再有对应证据。", shown=A0), "clarify"),
    ({"old":"PySide…信号和槽"}, candidate(shown="PySide…信号和槽"), "clarify"),
    ({"current":"虚构的用户输入"}, candidate(), "clarify"),
    ({"index":3}, candidate(), "clarify"),
])
def test_grounded_quote_must_exist_in_this_request_and_the_original_visible_pair(overrides, source, expected):
    decision = GroundedOwnershipCandidate.model_validate(proposal(**overrides))
    assert decide(decision, Q, [source]).outcome == expected

@pytest.mark.parametrize("focused", [False, True])
@pytest.mark.parametrize("evidence_valid", [False, True])
async def test_same_decision_validates_before_admission_and_calls_router_once(tmp_path, monkeypatch,
                                                                          focused, evidence_valid):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    seed(store, TID, Q0, A0)
    seed(store, BID, "Qt 与 PySide 的历史草稿", "别的项目的私有证据。", project="foreign")
    model = FakeModelClient([
        proposal(old="PySide 封装 Qt 信号和槽" if evidence_valid else "别的项目的私有证据"),
        reply("本例只演示回调差异。"),
    ])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    if focused:
        ui.focus = TID
    try:
        await ui.accept_input(Q)
        await manager.drain()
        routes = [r for r in model.requests if r.role == "intent_router"]
        assert len(routes) == 1
        assert routes[0].input_data["focused_choice"] == (1 if focused else None)
        assert len(routes[0].input_data["historical_candidates"]) == 1
        assert "别的项目" not in str(routes[0].input_data)
        history = list(store.history(TID))
        if evidence_valid:
            assert ui.submitted_task_id == TID
            assert history[-1]["text"] == Q and history[-1]["state"] == "completed"
        else:
            assert ui.pending is not None and ui.submitted_task_id is None and len(history) == 1
            assert len(manager.tasks) == 2
    finally:
        await manager.close()
        store.close()

def test_short_recall_needs_two_non_overlapping_shared_spans():
    from karen.task.ownership import recall_short_exchanges

    def session(answer):
        return IntentSession(messages=(Message(role="user", content="观察方法"),
                                       Message(role="assistant", content=answer)))
    q = "许帆与江石有什么关系？"
    assert recall_short_exchanges(q, session("许帆参加实验。")) == (0, [])
    _, evidence = recall_short_exchanges(q, session("许帆评议过江石的报告。"))
    assert [e["answer_index"] for e in evidence] == [1]


def test_scope_cannot_attach_a_side_effect_based_only_on_the_same_subject():
    raw = {**proposal(), "history_basis": "scope", "input_types": ["task_request"],
           "handling": "assess", "conversation_answer": False}
    decision = GroundedOwnershipCandidate.model_validate(raw)
    assert decide(decision, Q, [candidate()]).outcome == "independent"
