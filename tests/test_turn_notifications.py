"""System notifications for CLI turn outcomes, independent of task output."""
import asyncio
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient
from test_conversation_admission import FIRST, reply, route

from karen import IntentRecognizer, IntentSession, Karen, TaskTurn
from karen.intent.recognizer import ClarificationItem
from karen.task import TaskManager, console
from karen.task.manager import TaskEvent


@pytest.mark.parametrize(
    "state,label",
    [("completed", "本轮成功"), ("failed", "本轮失败"),
     ("waiting", "需要澄清"), ("waiting_approval", "需要审核"),
     ("cancelled", None), ("interrupted", None)],
)
async def test_task_turn_sends_only_its_outcome(monkeypatch, state, label):
    received = []
    printed = []
    manager = TaskManager(SimpleNamespace(record_response=lambda *a, **k: ()))
    private = "不应出现在系统通知里的详情"
    approval = {"tool": "file.read_text@1", "summary": private, "approval_id": "review-id"}
    session = IntentSession()
    if state == "waiting":
        session = session.model_copy(update={"clarification_items": (
            ClarificationItem(question_id="ask", text=private, asked_after=1),
        )})
    manager.events.put_nowait(TaskEvent(
        task_id="1234abcd", turn_id="turn-id", state=state,
        turn=TaskTurn(session.model_copy(update={"reply": private}) if state == "completed" else session),
        error=private if state == "failed" else None,
        approval=approval if state == "waiting_approval" else None,
    ))

    async def notify(text, title):
        received.append((text, title))
        return True

    async def read():
        await manager.events.join()
        raise EOFError

    monkeypatch.setattr(console, "notify_desktop", notify)
    code = await console.run_console(
        manager, IntentSession(), read_input=read, display=printed.append, desktop_turn_notifications=True,
    )
    assert code == (1 if state == "failed" else 0)
    assert len(received) == int(label is not None)
    if label:
        text, title = received[0]
        assert title == "Karen"
        assert label in text and "1234abcd" in text
        assert private not in text and "review-id" not in text


@pytest.mark.parametrize("kind,label", [("success", "本轮成功"), ("clarify", "需要澄清"), ("failed", "本轮失败")])
async def test_conversation_notification_is_not_a_task_and_does_not_block_input(monkeypatch, kind, label):
    reported = []
    printed = []
    entered = asyncio.Event()
    release = asyncio.Event()
    model_response = (
        {"decision": {"outcome": "needs_clarification", "questions": ["你指哪一处？"]}}
        if kind == "clarify" else reply("这是回答正文。")
    )
    agent = Karen(intent=IntentRecognizer(FakeModelClient([route(), model_response])), engine=SimpleNamespace())
    manager = TaskManager(agent)
    if kind == "failed":
        async def fail(*args, **kwargs):
            raise TimeoutError
        monkeypatch.setattr(agent, "answer_conversation", fail)

    async def notify(text, title):
        reported.append((text, title))
        entered.set()
        await release.wait()
        return False

    first = True
    async def read():
        nonlocal first
        if first:
            first = False
            return FIRST
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert len(printed) >= 2  # Terminal already showed the outcome.
            assert not manager.tasks
        finally:
            release.set()
        return "/exit"

    monkeypatch.setattr(console, "notify_desktop", notify)
    assert await console.run_console(
        manager, IntentSession(), read_input=read, display=printed.append, desktop_turn_notifications=True,
    ) == 0
    assert len(reported) == 1
    assert label in reported[0][0] and FIRST not in reported[0][0]


async def test_json_console_does_not_send_turn_notifications(monkeypatch):
    async def unwanted(*args):
        pytest.fail("json must not trigger macOS notifications")

    monkeypatch.setattr(console, "notify_desktop", unwanted)
    model = FakeModelClient([route(), reply("答案")])
    manager = TaskManager(Karen(intent=IntentRecognizer(model), engine=SimpleNamespace()))
    inputs = iter((FIRST, "/exit"))
    async def read():
        return next(inputs)
    assert await console.run_console(
        manager, IntentSession(), read_input=read, display=lambda *a, **k: None,
        json_output=True, desktop_turn_notifications=True,
    ) == 0


@pytest.mark.parametrize("written", [True, False])
async def test_iterm_turn_routes_one_notice_or_falls_back(monkeypatch, written):
    native = []
    legacy = []
    printed = []
    manager = TaskManager(SimpleNamespace(record_response=lambda *a, **k: ()))
    manager.events.put_nowait(TaskEvent(
        task_id="1234abcd", turn_id="turn-id", state="completed",
        turn=TaskTurn(IntentSession().model_copy(update={"reply": "正文只留在终端"})),
    ))

    def send(text, title):
        native.append((text, title))
        return written

    async def notify(text, title):
        legacy.append((text, title))
        return True

    async def read():
        await manager.events.join()
        raise EOFError

    monkeypatch.setattr(console, "notify_desktop", notify)
    assert await console.run_console(
        manager, IntentSession(), read_input=read, display=printed.append,
        desktop_turn_notifications=True, terminal_turn_sender=send,
    ) == 0
    assert any("正文只留在终端" in line for line in printed)
    text, title = native[0]
    assert len(native) == 1 and "本轮成功" in text and "1234abcd" in text
    assert "正文" not in text and title == "Karen"
    assert legacy == ([] if written else native)
