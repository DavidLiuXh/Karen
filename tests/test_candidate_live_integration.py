"""Actual task shortlist, grounded router and admission through one model call."""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import os
import pytest
from dynamic_graph import FakeModelClient, ModelResponse

from karen import IntentRecognizer, IntentSession, Karen, TaskTurn
from karen.intent.recognizer import Message
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_candidate_selection_repairs import manifest
from test_historical_task_routing import ownership
from test_ownership_content_recall import add_turn


@pytest.mark.parametrize("live", [False, True])
async def test_real_shortlist_survives_file_metadata_and_weaker_dual_lane_score(tmp_path, monkeypatch, live):
    if live and os.getenv("KAREN_CANDIDATE_LIVE") != "1":
        pytest.skip("opt-in live router")
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION","on")
    monkeypatch.setenv("KAREN_TASK_OWNERSHIP","shadow")
    store = TaskStore(tmp_path)
    now = datetime.now(UTC)
    query = "青垭坡的主要分期依据是什么？"
    title = "介绍青垭坡"
    answer = "青垭坡的早期聚落按陶器组合分成两期。"
    owner = "cafe0011"
    add_turn(store,owner,title,answer,now-timedelta(days=45))
    for i in range(16):
        add_turn(store,f"dead{i:04d}",f"处理文件{i}","操作完成。\n"+manifest(query),now)
    for i,name in enumerate(["白石河","乌云湾","西沙台"]):
        add_turn(store,f"feed{i:04d}",f"{name}的主要分期依据是什么？",
                 f"{name}的主要分期依据是地层关系。",now)
    add_turn(store,"aaaa0001",title,answer,now,project="foreign")
    backend=None
    if live:
        from karen.model.models import deepseek_client
        backend=deepseek_client()
    class Router(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            slate=request.input_data["historical_candidates"]
            assert len(slate)<=3
            row=next(c for c in slate if c["title"]==title)
            assert row["exchanges"][0]["answer"]==answer
            assert all("处理文件" not in c["title"] for c in slate)
            assert sum(c["title"]==title for c in slate)==1
            if backend is not None:
                result=await backend.generate(request)
                print("CANDIDATE-LIVE",result.payload,flush=True)
                return result
            return ModelResponse({
                **ownership(row["choice"],(1,)), "history_basis":"scope",
                "history_connections":[{"answer_index":1,"input_quote":"青垭坡","prior_quote":answer}],
            })
    model=Router()
    agent=Karen(intent=IntentRecognizer(model),engine=SimpleNamespace(list_capabilities=lambda: []))
    manager=TaskManager(agent,store=store)
    ui=TaskInteraction(manager,IntentSession())
    async def advance(session,text,**kwargs):
        return TaskTurn(session.model_copy(update={
            "reply":"合成答复。",
            "messages":(*session.messages,Message(role="user",content=text),Message(role="assistant",content="合成答复。")),
        }))
    monkeypatch.setattr(agent,"advance",advance)
    try:
        await ui.accept_input(query)
        await manager.drain()
        assert ui.submitted_task_id==owner
        assert len(model.requests)==1
        assert len(list(store.history(owner)))==2
    finally:
        await manager.close()
        store.close()
