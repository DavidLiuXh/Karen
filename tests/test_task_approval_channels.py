from types import SimpleNamespace

import pytest
from dynamic_graph import RunResult
from test_weixin_channel import Client, incoming, running, until

from karen import IntentSession, TaskTurn
from karen.channels.weixin import WeixinChannel, WeixinStore
from karen.channels.weixin.api import API_URL
from karen.channels.weixin.auth import Credentials
from karen.model.response import format_task_event
from karen.observability import Observer
from karen.task import TaskInteraction
from karen.task.storage import TaskStore


@pytest.mark.asyncio
async def test_approval_commands_bypass_task_routing_and_keep_approval_delivery_source():
    selected = []
    source = object()

    def decide_approval(approval_id, *, approved, source):
        selected.append((approval_id, approved, source))
        return approval_id == "approval-id"

    manager = SimpleNamespace(decide_approval=decide_approval)
    ui = TaskInteraction(manager, IntentSession(), routing_agent=object())

    await ui.accept_input("/approve approval-id", source=source)
    assert selected == [("approval-id", True, source)]
    assert ui.submitted_source is source

    await ui.accept_input("/deny approval-id", source=source)
    assert selected[-1] == ("approval-id", False, source)
    assert ui.submitted_source is None

    await ui.accept_input("/approve approval-id extra", source=source)
    assert len(selected) == 2


def test_approval_notification_names_action_and_explicit_decision_commands():
    event = SimpleNamespace(
        task_id="task-id",
        state="waiting_approval",
        approval={
            "approval_id": "approval-id",
            "tool": "file.read_text@1",
            "summary": "/workspace/report.txt",
        },
    )

    notification = format_task_event(event)
    assert "task-id" in notification
    assert "file.read_text@1" in notification
    assert "/workspace/report.txt" in notification
    assert "/approve approval-id" in notification
    assert "/deny approval-id" in notification


@pytest.mark.asyncio
async def test_standalone_weixin_resumes_the_same_turn_after_restart(tmp_path):
    credentials = Credentials("fake-bearer", "bot-account", "owner", API_URL)
    session = IntentSession(timezone="Asia/Shanghai")
    run_id = "a" * 32
    original_identifiers = []
    resumed_identifiers = []

    class ApprovalAgent:
        def __init__(self, task_store):
            self.task_store = task_store

        async def advance(self, received_session, text, *, task_id, turn_id, **kwargs):
            original_identifiers.append((task_id, turn_id, run_id))
            self.task_store.link_run(task_id, turn_id, run_id, received_session, "trace")
            result = RunResult(
                run_id=run_id,
                execution_status="AWAITING_APPROVAL",
                approval_requests=[{
                    "approval_id": "test-approval",
                    "tool": "file.read_text@1",
                    "summary": "/workspace/report.txt",
                }],
            )
            return TaskTurn(received_session, result)

        async def resume_execution(self, received_session, *, run_id, task_id, turn_id, **kwargs):
            resumed_identifiers.append((task_id, turn_id, run_id))
            return TaskTurn(received_session.model_copy(update={"reply": "已继续原任务"}))

        def record_response(self, *args, **kwargs):
            return ()

    def open_channel(store, task_store, client):
        return WeixinChannel(
            agent=ApprovalAgent(task_store), client=client, store=store,
            credentials=credentials, initial_session=session, observer=Observer(),
            task_store=task_store,
        )

    def sent_texts(client):
        return [(item["text_item"]["text"], kwargs["context_token"])
                for _, item, kwargs in client.sent]

    store_root = tmp_path / "weixin"
    task_root = tmp_path / "tasks"
    store = WeixinStore(store_root, credentials)
    tasks = TaskStore(task_root)
    first = Client()
    try:
        async with running(open_channel(store, tasks, first)):
            await first.batches.put({"msgs": [incoming("读取报告", identifier=1)]})
            await until(lambda: any("/approve test-approval" in text for text, _ in sent_texts(first)))
        assert len(original_identifiers) == 1
        assert resumed_identifiers == []
    finally:
        tasks.close()
        store.close()

    store = WeixinStore(store_root, credentials)
    tasks = TaskStore(task_root)
    second = Client()
    try:
        channel = open_channel(store, tasks, second)
        task_id, turn_id, _ = original_identifiers[0]
        assert channel.manager.tasks[task_id].state == "waiting_approval"
        async with running(channel):
            await second.batches.put({"msgs": [
                incoming("/approve test-approval", identifier=2, owner="stranger"),
                incoming(f"/task {task_id}", identifier=3),
            ]})
            await until(lambda: any("/approve test-approval" in text for text, _ in sent_texts(second)))
            assert resumed_identifiers == []
            approve = incoming("/approve test-approval", identifier=4)
            await second.batches.put({"msgs": [approve, approve]})
            await until(lambda: ("已继续原任务" in " ".join(text for text, _ in sent_texts(second))))

        assert resumed_identifiers == original_identifiers
        assert [(row["turn_id"], row["state"]) for row in tasks.history(task_id)] == [
            (turn_id, "completed"),
        ]
        assert any("已继续原任务" in text and token == "context-4"
                   for text, token in sent_texts(second))
    finally:
        tasks.close()
        store.close()
