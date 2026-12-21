"""Cross-layer ownership regressions using a synthetic durable task ledger."""

import os
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from dynamic_graph import ModelResponse, RunResult
from intent_helpers import ClarityAwareModel
from test_historical_task_routing import append_exchange, ownership, reply, seed

from karen import IntentRecognizer, IntentSession, Karen
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore


@pytest.mark.parametrize("real_router", [
    False,
    pytest.param(True, marks=pytest.mark.skipif(
        os.getenv("KAREN_OWNERSHIP_LIVE") != "1", reason="opt-in configured live model",
    )),
])
async def test_old_short_name_survives_competition_and_keeps_task_constraint(
    tmp_path, monkeypatch, real_router,
):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    monkeypatch.setenv("KAREN_TASK_OWNERSHIP", "shadow")
    old_id = "abcd0027"
    title = "研究各地古桥的建设史"
    constraint = "本任务始终只比较国内数据，后续都按这个口径。"
    proof = "蓝纱桥采用多道砖拱券，拱券承托桥面。"
    query = "蓝纱桥的拱券结构有何特色？"
    store = TaskStore(tmp_path)
    seed(store, old_id, title + "。" + constraint, "了解，后续遵守这个口径。")
    append_exchange(store, old_id, "河谷桥梁有哪些结构？", proof)
    old_time = (datetime.now(UTC) - timedelta(days=45)).isoformat()
    with store.db:
        store.db.execute("UPDATE tasks SET title=? WHERE task_id=?", (title, old_id))
        store.db.execute("UPDATE task_turns SET received_at=? WHERE task_id=?", (old_time, old_id))
    for i in range(25):
        seed(store, f"beef{i:04x}", f"拱券结构教学目录第 {i} 篇",
             "拱券结构一章只是目录，未解释任何具体桥梁。")

    backend = None
    if real_router:
        from karen.model.models import deepseek_client
        backend = deepseek_client()

    class Model(ClarityAwareModel):
        async def generate(self, request):
            if request.role == "intent_router":
                self.requests.append(request)
                if backend is not None:
                    return await backend.generate(request)
                candidate = next(c for c in request.input_data["historical_candidates"] if c["title"] == title)
                evidence = next(e for e in candidate["exchanges"] if proof in e["answer"])
                index = evidence["answer_index"]
                return ModelResponse({
                    **ownership(candidate["choice"], (index,)), "history_basis": "scope",
                    "history_connections": [{"answer_index": index, "input_quote": "蓝纱桥",
                                             "prior_quote": proof}],
                })
            assert constraint in repr(request.input_data)
            if request.role == "intent_response":
                self.requests.append(request)
                return ModelResponse(reply("按国内范围，蓝纱桥以多道砖拱券承托桥面。"))
            if request.role == "intent":
                self.requests.append(request)
                return ModelResponse({"decision": {"outcome": "ready", "goal": {
                    "objective": "Produce a synthetic result", "success_criteria": ["answer"],
                }}})
            return await super().generate(request)

    model = Model([])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))

    async def plan(session, policy, cancellation_token, task_id, turn_id, trace_id, **options):
        assert constraint in repr(session.goal.context)
        return RunResult(run_id=turn_id, execution_status="COMPLETED", output_complete=True,
                         outputs={"answer": "合成结果。"}), ()

    agent._run_goal = plan
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    try:
        await ui.accept_input(query)
        await manager.drain()
        assert ui.submitted_task_id == old_id
        final = list(store.history(old_id))[-1]
        assert final["text"] == query and final["state"] == "completed"
        assert sum(r.role == "intent_router" for r in model.requests) == 1
    finally:
        await manager.close()
        store.close()
