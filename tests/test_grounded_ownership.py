from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient
from test_historical_task_routing import ownership, reply, seed

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import GroundedOwnershipCandidate, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.ownership_decision import Candidate, decide
from karen.task.storage import TaskStore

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


@pytest.mark.parametrize("focused,ambiguous", [(False, False), (True, False), (True, True)])
async def test_auto_focus_does_not_crowd_out_the_third_historical_candidate(
    tmp_path, monkeypatch, focused, ambiguous,
):
    from dynamic_graph import ModelResponse

    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    store = TaskStore(tmp_path)
    focus_id, portrait_id, comparison_id, topic_id, foreign_id = (
        "feed0001", "feed0002", "feed0003", "feed0004", "feed0005",
    )
    title_focus = "整理本周海运新闻"
    title_portrait = "沈言做过哪些研究？"
    title_comparison = "沈言和程明的观点有何不同？"
    title_topic = "研究青岚遗址的发现、分期与传播"
    question = "讲解青岚文化名称的由来"
    evidence = "青岚文化考古研究围绕青岚遗址及同类遗存。"
    seed(store, focus_id, title_focus, "汇总航运和贸易政策。")
    seed(store, portrait_id, title_portrait, "沈言也研究青岚文化。")
    seed(store, comparison_id, title_comparison, "两人都曾研究青岚文化。")
    seed(store, topic_id, title_topic, evidence)
    seed(store, foreign_id, "别的项目的青岚文化档案", "另一个项目的片段", project="private")

    # Reproduce the recorded shortlist ranks without depending on keyword
    # weights. The production projection, validation and admission still run.
    scores = {title_portrait: 30, title_comparison: 20, title_topic: 10}
    def rank(_cues, session, *, query):
        q, a = session.messages[:2]
        return (scores[q.content], [{
            "answer_index": 1, "question": q.content, "answer": a.content,
        }]) if q.content in scores else (0, [])

    monkeypatch.setenv("KAREN_TASK_OWNERSHIP", "shadow")
    monkeypatch.setattr("karen.task.interaction.implicit_task_evidence", rank)

    class Router(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            if request.role != "intent_router":
                return ModelResponse(reply("名称和遗址考古沿革有关。"))
            choices = request.input_data["historical_candidates"]
            task = next((row for row in choices if row["title"] == title_topic), None)
            if ambiguous:
                return ModelResponse({**ownership(ambiguous=True), "history_connections": []})
            if task is None:
                return ModelResponse({**ownership(), "history_connections": []})
            return ModelResponse({
                **ownership(task["choice"], (1,)), "history_basis": "scope",
                "history_connections": [{
                    "answer_index": 1, "input_quote": "青岚文化名称", "prior_quote": evidence,
                }],
            })

    model = Router()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = focus_id if focused else None
    try:
        text = await ui.accept_input(question)
        await manager.drain()
        requests = [r for r in model.requests if r.role == "intent_router"]
        assert len(requests) == 1
        r = requests[0]
        assert r.input_data["focused_choice"] == (1 if focused else None)
        assert [row["title"] for row in r.input_data["historical_candidates"]] == (
            ([title_focus] if focused else []) + [title_portrait, title_comparison, title_topic]
        )
        assert "另一个项目" not in str(r.input_data)
        assert len(list(store.history(focus_id))) == 1
        if ambiguous:
            assert f"/use {topic_id}" in text
            assert len(list(store.history(topic_id))) == 1
        else:
            assert ui.submitted_task_id == topic_id
            assert list(store.history(topic_id))[-1]["text"] == question
            assert list(store.history(topic_id))[-1]["state"] == "completed"
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("basis", ["scope", "direct"])
def test_true_but_generic_echo_cannot_attach_different_objects(basis):
    current = "语言模型为什么要分词？"
    q = "怎样做纸质比例模型？"
    a = "这个模型可以用纸板制作。"
    source = Candidate(TID, 20, ({"answer_index": 1, "question": q, "answer": a},), (
        Message(role="user", content=q), Message(role="assistant", content=a),
    ))
    raw = proposal(current="模型", old="模型")
    raw["history_basis"] = basis
    outcome = decide(GroundedOwnershipCandidate.model_validate(raw), current, [source])
    assert (outcome.outcome, outcome.reason) == ("clarify", "echo_only_connection")


def test_nonlexical_alias_can_have_a_verified_concrete_connection():
    q = "北门集散站如何安排旧线路？"
    a = "北门集散站作为临时枢纽连接三条支线。"
    source = Candidate(TID, 20, ({"answer_index": 1, "question": q, "answer": a},), (
        Message(role="user", content=q), Message(role="assistant", content=a),
    ))
    raw = proposal(current="临时枢纽", old="北门集散站作为临时枢纽连接三条支线")
    current = "它作为临时枢纽还承担什么功能？"
    assert decide(GroundedOwnershipCandidate.model_validate(raw), current, [source]).outcome == "attach"


def test_a_cited_full_proposition_remains_valid_when_the_user_repeats_it():
    current = "PySide 封装 Qt 信号和槽，这个结论有依据吗？"
    decision = GroundedOwnershipCandidate.model_validate(
        proposal(current="PySide 封装 Qt 信号和槽"),
    )
    assert decide(decision, current, [candidate()]).outcome == "attach"


@pytest.mark.parametrize("ambiguous", [False, True])
async def test_only_compared_tasks_can_affect_grounded_admission(tmp_path, ambiguous):
    from datetime import UTC, datetime

    store = TaskStore(tmp_path)
    ids = ["adad0001", "adad0002", "adad0003", "adad0004", "adad0005"]
    seed(store, ids[0], Q0, A0)
    for i, tid in enumerate(ids[1:], 1):
        seed(store, tid, f"其他研究 {i}", f"其他研究的材料 {i}")
    model = FakeModelClient([reply("同一任务的回调解答。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = ids[0]
    ranked = []
    for i, (tid, score) in enumerate(zip(ids, (0, 40, 30, 20, 12), strict=True)):
        task = manager.tasks[tid]
        session = manager.session_for(task)
        ranked.append((score, {"task_id": tid, "turn_no": task.turn_count, "title": task.title},
                       task, session, [{"answer_index": 1, "question": session.messages[0].content,
                                        "answer": session.messages[1].content}]))
    calls = 0

    async def classify(text, slate, recent, waiting, *, focused_choice):
        nonlocal calls
        calls += 1
        assert focused_choice == 1 and len(slate) == 4
        raw = {**ownership(ambiguous=True), "history_connections": []} if ambiguous else proposal()
        return GroundedOwnershipCandidate.model_validate(raw)

    try:
        answer = await ui._select_history_owner(classify, Q, datetime.now(UTC), None, ranked,
                                                grounded=True, focus_snapshot=ids[0])
        await manager.drain()
        assert calls == 1
        if ambiguous:
            for tid in ids[:4]:
                assert f"/use {tid}" in answer
            assert f"/use {ids[4]}" not in answer
            assert ui.submitted_task_id is None
        else:
            assert ui.submitted_task_id == ids[0]
            assert list(store.history(ids[0]))[-1]["state"] == "completed"
    finally:
        await manager.close()
        store.close()
