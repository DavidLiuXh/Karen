"""Opt-in real router, synthetic replies/plans, actual admission and durable ledger."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamic_graph import RunResult
from dynamic_graph.models.client import ModelResponse
from intent_helpers import ClarityAwareModel
from karen import IntentRecognizer, IntentSession, Karen
from karen.context.todos import TODO_USER_INPUT
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_historical_task_routing import seed, reply

CASES = json.loads((Path(__file__).parent / "fixtures/ownership_dialogues.json").read_text())

class MixedModel(ClarityAwareModel):
    def __init__(self, backend):
        super().__init__([])
        self.backend = backend
        self.item = {}

    async def generate(self, request):
        if request.role == "intent_router":
            self.requests.append(request)
            result = await self.backend.generate(request)
            if os.getenv("KAREN_OWNERSHIP_REPLAY_DEBUG") == "1":
                print("ROUTE", request.input_data.get("text"),
                      [x["title"] for x in request.input_data.get("historical_candidates", ())],
                      result.payload, flush=True)
            return result
        if request.role == "intent_response":
            self.requests.append(request)
            return ModelResponse(reply(self.item.get("a", "Synthetic reply.")))
        if request.role == "intent":
            self.requests.append(request)
            return ModelResponse({"decision": {"outcome": "ready", "goal": {
                "objective": "Produce a synthetic result", "success_criteria": ["preserve its subject"]
            }}})
        return await super().generate(request)


@pytest.mark.skipif(os.getenv("KAREN_OWNERSHIP_LIVE") != "1", reason="opt-in configured live model")
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
async def test_dialogue_task_ownership(case, tmp_path):
    from karen.model.models import deepseek_client

    ids = {"A": "cafe0011", "B": "cafe0022"}
    model = MixedModel(deepseek_client())
    ctx = IntentSession()
    store = TaskStore(tmp_path)
    for name, q, a in case["seed"]:
        seed(store, ids[name], q, a)
    plans = []
    def start():
        agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
        async def plan(session, policy, cancellation_token, task_id, turn_id, trace_id, workflow=None, **options):
            plans.append(task_id)
            return RunResult(run_id=turn_id, execution_status="COMPLETED", output_complete=True,
                             outputs={"answer": model.item.get("a", "Synthetic result.")}), ()
        agent._run_goal = plan
        mgr = TaskManager(agent, store=store)
        return mgr, TaskInteraction(mgr, ctx)
    manager, ui = start()
    ui.focus = ids.get(case.get("focus"))
    results = []
    try:
        for index, item in enumerate(case["turns"]):
            if item.get("restart"):
                await manager.close()
                store.close()
                store = TaskStore(tmp_path)
                manager, ui = start()
            old = set(manager.tasks)
            model.item = item
            q = item["q"]
            if q.startswith("/use "):
                q = "/use " + ids[q.split()[1]]
            before = len(model.requests)
            await ui.accept_input(q, source=TODO_USER_INPUT)
            await manager.drain()
            actual = ui.submitted_task_id
            route_count = sum(r.role == "intent_router" for r in model.requests[before:])
            expected = item["to"]
            if expected == "clarify":
                passed = actual is None and ui.pending is not None and set(manager.tasks) == old
            elif expected == "new":
                passed = (actual is not None and actual not in old) or (actual is None and ui.pending is None)
            elif expected == "C" and expected not in ids:
                passed = actual is not None and actual not in old
                if passed:
                    ids[expected] = actual
            else:
                passed = actual == ids.get(expected) and actual is not None
            if actual is not None:
                latest = list(store.history(actual))[-1]
                passed = passed and latest["state"] == "completed" and (
                    q.startswith("/") or latest["text"] == q
                )
            if item.get("plan"):
                passed = passed and bool(plans) and plans[-1] == ids[expected]
            passed = passed and route_count <= 1 and (q.startswith("/") or route_count == 1)
            result = {"case": case["id"], "turn": index+1, "expected": expected,
                      "actual": actual, "pending": bool(ui.pending), "routers": route_count,
                      "passed": passed}
            print(json.dumps(result, ensure_ascii=False), flush=True)
            results.append(result)
        assert all(r["passed"] for r in results), results
    finally:
        await manager.close()
        store.close()


@pytest.mark.skipif(os.getenv("KAREN_OWNERSHIP_LIVE") != "1", reason="opt-in configured live model")
@pytest.mark.parametrize("question,ambiguous", [
    ("帮我打开第二份报告", False),
    ("帮我打开其中一份报告", True),
])
async def test_result_action_clarity_stays_in_owner(question, ambiguous, tmp_path):
    """Real ownership and clarity/goal, no external tool or filesystem delivery."""
    from karen.model.models import deepseek_client

    class RealIntent(MixedModel):
        async def generate(self, request):
            if request.role in {"intent_clarity", "intent_clarity_review", "intent", "intent_goal_review"}:
                self.requests.append(request)
                return await self.backend.generate(request)
            return await super().generate(request)

    store = TaskStore(tmp_path)
    task_id = "feed0011"
    original = "第一份报告是 /tmp/streaming.html，第二份报告是 /tmp/batching.html。"
    seed(store, task_id, "整理流式和批量测试报告", original)
    seed(store, "feed0012", "打开别的本地报告", "已发出 /tmp/other.html 的打开请求。")
    model = RealIntent(deepseek_client())
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    plans = []

    async def plan(session, policy, cancellation_token, task_id, turn_id, trace_id, **options):
        plans.append(session.goal.model_dump(mode="json"))
        return RunResult(run_id=turn_id, execution_status="COMPLETED", output_complete=True,
                         outputs={"answer": "synthetic completion; not actually opened"}), ()

    agent._run_goal = plan
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    ui.focus = task_id
    try:
        await ui.accept_input(question, source=TODO_USER_INPUT)
        await manager.drain()
        assert ui.submitted_task_id == task_id
        assert len(manager.tasks) == 2
        assert sum(r.role == "intent_router" for r in model.requests) == 1
        clarity = next(r for r in model.requests if r.role == "intent_clarity")
        assert original in str(clarity.input_data)
        state = manager.tasks[task_id].state
        print(json.dumps({"question": question, "state": state, "plans": len(plans)}, ensure_ascii=False))
        if ambiguous:
            assert state == "waiting" and not plans
        else:
            assert state == "completed" and len(plans) == 1
            assert "/tmp/batching.html" in str(plans[0]["inputs"]) + plans[0]["objective"]
    finally:
        await manager.close()
        store.close()
