from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient, ModelResponse
from test_historical_task_routing import ownership, reply

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import Message
from karen.task import TaskInteraction, TaskManager
from karen.task.history_recall import completed_evidence
from karen.task.storage import TaskStore

QUESTION = "蓝纱桥的拱券结构有何特色？"
TITLE = "石桥的历史"
PROOF = "蓝纱桥采用多道砖拱券，拱券承托桥面。"
OWNER = "cafe0001"


def add_turn(store, key, question, answer, at, n=1, *, state="completed", session=None, project=None):
    start = session or IntentSession(user_context={"project_id": project})
    session = start.model_copy(update={
        "messages": (*start.messages, Message(role="user", content=question),
                     Message(role="assistant", content=answer)),
        "reply": answer,
    })
    turn_id = f"{key}-{n}"
    store.enqueue(key, question, session, turn_id, question, at, n)
    store.start(turn_id)
    store.settle(key, turn_id, session, state=state,
                 deliverables=({"kind": "text", "text": answer},))
    return session


class Router(FakeModelClient):
    async def generate(self, request):
        self.requests.append(request)
        if request.role != "intent_router":
            return ModelResponse(reply("沿用石桥历史中的拱券材料。"))
        candidates = request.input_data.get("historical_candidates", [])
        owner = next(c for c in candidates if c["title"] == TITLE)
        evidence = next(e for e in owner["exchanges"] if PROOF in e["answer"])
        assert all("未完成的诊断" not in str(c) for c in candidates)
        return ModelResponse({
            **ownership(owner["choice"], (evidence["answer_index"],)), "history_basis": "scope",
            "history_connections": [{
                "answer_index": evidence["answer_index"], "input_quote": "蓝纱桥", "prior_quote": PROOF,
            }],
        })


@pytest.mark.parametrize("terminal", ["completed", "failed"])
async def test_content_recall_survives_age_distractors_and_long_history(tmp_path, monkeypatch, terminal):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    monkeypatch.setenv("KAREN_TASK_OWNERSHIP", "shadow")
    store = TaskStore(tmp_path)
    now = datetime.now(UTC)
    base = now - timedelta(days=45)
    session = add_turn(store, OWNER, TITLE, PROOF, base)
    for i in range(2, 16):
        session = add_turn(store, OWNER, f"其他讨论 {i}", "没有记录具体桥梁。",
                           base, i, session=session)
    if terminal == "failed":
        add_turn(store, OWNER, "另起一次未完成的诊断", "未完成的诊断只用于此合成用例。",
                 base, 16, session=session, state=terminal)
    for i in range(35):
        add_turn(store, f"feed{i:04d}", f"目录条目 {i}，拱券结构",
                 "拱券结构一章只是目录，不归纳任何桥梁。", now)
    add_turn(store, "cafe0002", "外部项目的蓝纱桥", PROOF, now, project="foreign")
    model = Router()
    manager = TaskManager(Karen(intent=IntentRecognizer(model),
                                 engine=SimpleNamespace(list_capabilities=lambda: [])), store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        await ui.accept_input(QUESTION)
        await manager.drain()
        requests = [r for r in model.requests if r.role == "intent_router"]
        assert len(requests) == 1
        slate = requests[0].input_data["historical_candidates"]
        assert len(slate) <= 3
        assert "外部项目" not in str(slate)
        assert any(e["answer_index"] == 1 and e["answer"] == PROOF
                   for c in slate if c["title"] == TITLE for e in c["exchanges"])
        if terminal == "completed":
            assert ui.submitted_task_id == OWNER
            assert [r["text"] for r in store.history(OWNER)][-1] == QUESTION
        else:
            assert ui.submitted_task_id is None
            assert ui.pending is not None
            assert list(store.history(OWNER))[-1]["state"] == "failed"
            assert not any(r.role == "intent_response" for r in model.requests)
    finally:
        await manager.close()
        store.close()


def test_failed_prefix_rejects_unproven_or_nonunique_delivery():
    pair = (Message(role="user", content=TITLE), Message(role="assistant", content=PROOF))
    session = IntentSession(messages=pair)
    row = {"evidence_question": TITLE, "evidence_answer": PROOF}
    assert completed_evidence(session, row).messages == pair
    assert completed_evidence(session, {**row, "evidence_answer": None}) is None
    assert completed_evidence(session.model_copy(update={"messages": (*pair, *pair)}), row) is None


def test_content_pool_preserves_task_state_and_recent_legacy_contract(tmp_path):
    store = TaskStore(tmp_path)
    now = datetime.now(UTC)
    try:
        for i, status in enumerate(("failed", "waiting", "waiting_approval", "completed")):
            key = f"cafe{i:04d}"
            old = add_turn(store, key, TITLE, PROOF, now - timedelta(days=40))
            add_turn(store, key, "Status", "Latest", now, 2, state=status, session=old)
        opts = {"project": None, "channel": "cli", "after": now - timedelta(days=30)}
        assert [r["task_id"] for r in store.recent_history_candidates(**opts)] == ["cafe0003"]
        rows = store.recent_history_candidates(**opts, evidence_terms=(("蓝纱桥",), ()))
        assert [(r["task_id"], r["state"]) for r in rows] == [
            ("cafe0003", "completed"), ("cafe0000", "failed"),
        ]
        assert not store.recent_history_candidates(**{**opts, "channel": "weixin"},
                                                   evidence_terms=(("蓝纱桥",), ()))
    finally:
        store.close()
