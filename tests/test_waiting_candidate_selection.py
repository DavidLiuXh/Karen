"""Pending task evidence must be selected for relevance before the prompt cap."""
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient, ModelResponse

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent.recognizer import ClarificationItem, Message
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_historical_task_routing import ownership, seed

TARGET = "cafe0099"
TITLE = "星河报告发布"
QUESTION = "星河报告发布到哪个地址？"
REQUEST = "星河报告发布到内部主页。"


def add_waiting(store, key, title, questions, *, project=None):
    session = IntentSession(
        user_context={"project_id": project},
        messages=(Message(role="user", content=title),
                  Message(role="assistant", content="\n".join(questions))),
        clarification_items=tuple(ClarificationItem(question_id=f"q{i}", text=q, asked_after=1)
                                  for i, q in enumerate(questions)),
    )
    turn_id = key+"-waiting"
    store.enqueue(key,title,session,turn_id,title,datetime.now(UTC),1)
    store.start(turn_id)
    store.settle(key,turn_id,session,"waiting")


@pytest.mark.parametrize("focused", [True, False])
@pytest.mark.parametrize("overflow", [False, True])
@pytest.mark.parametrize("live", [False, True])
async def test_target_waiting_task_and_third_question_survive_cap(tmp_path, monkeypatch, focused, overflow, live):
    import os
    if live and os.getenv("KAREN_WAITING_LIVE") != "1":
        pytest.skip("opt-in real router")
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION","on")
    store = TaskStore(tmp_path)
    if focused:
        seed(store,"cafe0001","统计星河报告的延迟","星河报告的平均延迟是12毫秒。")
    for i in range(9 if overflow else 2):
        add_waiting(store,f"dead{i:04d}",f"背景事项{i}",["请提供日期？","需要几份？"])
    add_waiting(store,TARGET,TITLE,["选择输出语言？","文件名是什么？",QUESTION])
    add_waiting(store,"cafe0088","外部项目",["外部星河报告发布到哪个地址？"],project="foreign")
    backend = None
    if live:
        from karen.model.models import deepseek_client
        backend = deepseek_client()

    class Router(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            assert request.role=="intent_router"
            waiting = request.input_data["waiting_tasks"]
            assert len(waiting) <= 8
            assert all(len(x["questions"]) <= 2 for x in waiting)
            assert all("外部" not in str(x) for x in waiting)
            target = next(x for x in waiting if x["title"] == TITLE)
            assert QUESTION in target["questions"]
            if backend:
                result=await backend.generate(request)
                print("WAIT-LIVE",focused,overflow,result.payload,flush=True)
                return result
            return ModelResponse({
                **ownership(direct=False), "task_relation":"continue","input_types":["task_control"],
                "history_connections":[], "history_rejected_choice":1 if focused else None,
                "history_rejection":"different_scope" if focused else None,
                "waiting_connection":{"choice":target["choice"],"question_quote":QUESTION,"input_quote":REQUEST},
            })
    model=Router()
    agent=Karen(intent=IntentRecognizer(model),engine=SimpleNamespace(list_capabilities=lambda: []))
    manager=TaskManager(agent,store=store)
    ui=TaskInteraction(manager,IntentSession())
    if focused:
        ui.focus="cafe0001"
    try:
        msg=await ui.accept_input(REQUEST)
        assert ui.pending and ui.pending[0]==REQUEST
        assert ui.submitted_task_id is None
        assert len(model.requests)==1
        assert "/use "+TARGET in msg
        assert manager.tasks[TARGET].state=="waiting"
        assert len(list(store.history(TARGET)))==1
    finally:
        await manager.close()
        store.close()


async def test_unrelated_new_input_not_blocked_by_more_than_eight_pending(tmp_path,monkeypatch):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION","on")
    store=TaskStore(tmp_path)
    for i in range(10):
        add_waiting(store,f"dead{i:04d}",f"背景事项{i}",["请提供日期？","需要几份？"])
    model=FakeModelClient([
        {**ownership(),"history_connections":[],"waiting_connection":None,"task_relation":"new"},
        {"decision":{"outcome":"reply","answer":"哈希表用散列函数定位存储位置。"}},
    ])
    agent=Karen(intent=IntentRecognizer(model),engine=SimpleNamespace(list_capabilities=lambda: []))
    manager=TaskManager(agent,store=store)
    ui=TaskInteraction(manager,IntentSession())
    try:
        answer=await ui.accept_input("什么是哈希表？")
        assert answer=="哈希表用散列函数定位存储位置。"
        assert ui.pending is None and len(model.requests)==2
        assert sum(r.role=="intent_router" for r in model.requests)==1
        assert len(model.requests[0].input_data["waiting_tasks"])==8
        assert all(task.state=="waiting" for task in manager.tasks.values())
    finally:
        await manager.close()
        store.close()


async def test_foreign_pending_candidates_are_not_shown_or_block_independent_chat(tmp_path,monkeypatch):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION","on")
    store=TaskStore(tmp_path)
    add_waiting(store,TARGET,TITLE,[QUESTION],project="foreign")
    model=FakeModelClient([
        {"input_types":["question"],"handling":"respond","task_relation":"new",
         "conversation_answer":True,"reason":"independent"},
        {"decision":{"outcome":"reply","answer":"这是独立回答。"}},
    ])
    agent=Karen(intent=IntentRecognizer(model),engine=SimpleNamespace(list_capabilities=lambda: []))
    manager=TaskManager(agent,store=store)
    ui=TaskInteraction(manager,IntentSession())
    try:
        answer=await ui.accept_input("什么是哈希表？")
        assert answer=="这是独立回答。"
        assert all(not r.input_data.get("waiting_tasks") for r in model.requests)
        assert ui.pending is None
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize("quote,valid", [
    ("选择语言？", True),
    ("发布到哪里？", True),
    ("选择语言？\n发布到哪里？", True),
    ("发布到哪里？\n选择语言？", False),
    ("发布到哪里？\n另一个任务的地址？", False),
    ("发布到哪里", False),
])
def test_waiting_quote_validation_does_not_join_other_tasks_or_partial_text(quote,valid):
    from karen.intent.ownership import waiting_quote_matches
    assert waiting_quote_matches(quote, ["选择语言？","发布到哪里？"]) is valid


async def test_same_waiting_task_exact_joined_questions_do_not_retry_router(tmp_path,monkeypatch):
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION","on")
    store=TaskStore(tmp_path)
    questions=["选择输出语言？", QUESTION]
    add_waiting(store,TARGET,TITLE,questions)
    add_waiting(store,"cafe0088","其他任务",["另外的地址？"])
    payload={**ownership(direct=False), "task_relation":"continue","input_types":["task_control"],
             "history_connections":[], "waiting_connection":{"choice":1,
             "question_quote":"\n".join(questions),"input_quote":REQUEST}}
    model=FakeModelClient([payload])
    agent=Karen(intent=IntentRecognizer(model),engine=SimpleNamespace(list_capabilities=lambda: []))
    manager=TaskManager(agent,store=store)
    ui=TaskInteraction(manager,IntentSession())
    try:
        msg=await ui.accept_input(REQUEST)
        assert ui.pending and ui.submitted_task_id is None
        assert "/use "+TARGET in msg and len(model.requests)==1
    finally:
        await manager.close()
        store.close()
