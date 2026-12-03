"""Exercise source verification, clock boundaries and explicit task admission."""

import asyncio
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from dynamic_graph.models.client import ModelResponse
from test_context import LocalEmbeddings, MemoryModel

from karen.context import ContextEvent, ContextMemory
from karen.context.todos import TODO_CAPTURE, TodoStore
from karen.intent import IntentSession
from karen.task.console import run_console
from karen.task.manager import TaskManager
from karen.task.storage import TaskStore
from karen.task.todos import TodoConsole

ZONE = ZoneInfo("Asia/Shanghai")
MORNING = datetime(2026, 12, 4, 9, tzinfo=ZONE)
COMMITMENT = "我明天要提交报表。"
FOLLOW_UP = "我会跟进样本位置。"
RESCHEDULE = "提交报表改到后天。"
COMPLETE = "我已经提交报表了。"
CANCEL = "不用跟进样本位置了。"


def event(key, content, *, role="user_message", capture=True, offset=0):
    return ContextEvent(
        event_id=key, conversation_id="frozen", request_id=key, event_type=role,
        occurred_at=datetime(2026, 12, 3, 16, tzinfo=UTC) + timedelta(minutes=offset),
        timezone=ZONE.key,
        payload={"content": content, **({TODO_CAPTURE: True} if capture else {})},
    )


def change(action, quote, title, due=None):
    return {"action": action, "quote": quote, "title": title, "due": due}


class TodoModel(MemoryModel):
    def __init__(self, changes):
        super().__init__()
        self.changes = changes

    def extract_event(self, item):
        extraction = super().extract_event(item)
        if item["payload"].get(TODO_CAPTURE):
            extraction["todos"] = self.changes.get(item["payload"]["content"], [])
        return extraction

    async def generate(self, request):
        if request.role == "memory_extract" and "open_todo_titles" not in request.input_data:
            self.requests.append(request)
            if "new_event_ids" in request.input_data:
                return ModelResponse({"events": [
                    {"event_id": item["event_id"], **MemoryModel.extract_event(self, item)}
                    for item in request.input_data["events"]
                    if item["event_id"] in request.input_data["new_event_ids"]
                ]})
            item = next(
                item for item in request.input_data["events"]
                if item["event_id"] == request.input_data["new_event_id"]
            )
            return ModelResponse(MemoryModel.extract_event(self, item))
        return await super().generate(request)


async def write(memory, item):
    receipt = memory.submit(item)
    await memory.flush(receipt)


async def test_capture_and_update_with_exact_user_evidence(tmp_path):
    wish = "希望以后能多运动。"
    proposal = "建议你联系图书馆。"
    changes = {
        COMMITMENT: [change("add", COMMITMENT, "提交报表", "2026-12-04")],
        FOLLOW_UP: [change("add", FOLLOW_UP, "跟进样本位置")],
        RESCHEDULE: [change("reschedule", RESCHEDULE, "提交报表", "2026-12-05")],
        COMPLETE: [change("done", COMPLETE, "提交报表")],
        CANCEL: [change("cancel", CANCEL, "跟进样本位置")],
        wish: [change("add", "我会多运动。", "多运动")],
        proposal: [change("add", proposal, "联系图书馆")],
    }
    model = TodoModel(changes)
    memory = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await memory.start()
    store = TodoStore(memory.storage)
    try:
        await write(memory, event("off", COMMITMENT, capture=False))
        await write(memory, event("assistant", proposal, role="assistant_message"))
        await write(memory, event("wish", wish))
        assert store.open() == []

        original = event("one", COMMITMENT)
        await write(memory, original)
        await write(memory, original)
        row, = store.open()
        assert (row["due"], row["event_id"], row["quote"]) == ("2026-12-05", "one", COMMITMENT)
        await write(memory, event("two", FOLLOW_UP, offset=1))
        await write(memory, event("reschedule", RESCHEDULE, offset=2))
        row, no_date = store.open()
        assert (row["due"], row["current_event_id"], row["current_quote"]) == (
            "2026-12-06", "reschedule", RESCHEDULE,
        )
        assert row["event_id"] == "one"
        assert no_date["due"] is None
        await write(memory, event("done", COMPLETE, offset=3))
        await write(memory, event("cancel", CANCEL, offset=4))
        assert store.open() == []
        assert [request.role for request in model.requests] == ["memory_extract"] * 8
        assert model.requests[3].input_data["todo_local_dates"] == {"one": "2026-12-04"}
        assert "todo_local_dates" not in model.requests[0].input_data
    finally:
        await memory.close()


async def test_batched_capture_checks_event_role_and_ambiguous_updates(tmp_path):
    duplicate = "我也要提交报表。"
    model = TodoModel({
        COMMITMENT: [change("add", COMMITMENT, "提交报表")],
        duplicate: [change("add", duplicate, "提交报表")],
        COMPLETE: [change("done", COMPLETE, "提交报表")],
    })
    memory = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await memory.start()
    try:
        first = event("first", COMMITMENT)
        response = event("response", duplicate, role="assistant_message", offset=1).model_copy(
            update={"request_id": first.request_id},
        )
        memory.submit(first, deferred=True)
        memory.submit(response, deferred=True)
        memory.finish_request(first.conversation_id, first.request_id)
        await memory.flush()
        store = TodoStore(memory.storage)
        assert len(store.open()) == 1
        assert len(model.requests) == 1
        assert "new_event_ids" in model.requests[0].input_data
        await write(memory, event("second", duplicate, offset=2))
        await write(memory, event("ambiguous", COMPLETE, offset=3))
        assert len(store.open()) == 2
    finally:
        await memory.close()


def seed(storage, values, *, now=MORNING - timedelta(hours=1)):
    from karen.context.todos import TodoChange

    with storage.connection() as conn:
        for index, (title, due) in enumerate(values):
            phrase = due.isoformat() if due else None
            text = f"我会在{phrase}完成{title}。" if phrase else f"我会{title}。"
            item = event(title, text, offset=index)
            TodoStore.apply(conn, item, [
                TodoChange(action="add", quote=text, title=title, due=due, due_phrase=phrase),
            ], now + timedelta(seconds=index))


def test_daily_startup_check_orders_bounds_and_remembers_last_scan(tmp_path):
    from karen.context.storage import Storage

    storage = Storage(tmp_path)
    storage.initialize()
    store = TodoStore(storage)
    seed(storage, [
        ("远期", date(2026, 12, 12)), ("未定", None), ("边界", date(2026, 12, 11)),
        ("逾期", date(2026, 12, 3)), ("今天", date(2026, 12, 4)),
        ("明天", date(2026, 12, 5)), ("后天", date(2026, 12, 6)),
    ])
    assert store.daily(MORNING - timedelta(seconds=1)) == []
    assert [row["title"] for row in store.daily(MORNING + timedelta(hours=3))] == [
        "逾期", "今天", "明天", "后天", "边界",
    ]
    assert TodoStore(storage).daily(MORNING + timedelta(hours=4)) == []
    for row in store.open():
        if row["due"]:
            store.update(row["id"], "dismiss")
    seed(storage, [("新未定", None)], now=MORNING + timedelta(days=1))
    assert [row["title"] for row in store.daily(MORNING + timedelta(days=2))] == ["新未定"]
    assert store.daily(MORNING + timedelta(days=3)) == []
    assert store.daily(MORNING + timedelta(days=3, hours=1)) == []


async def test_cli_daily_delivery_does_not_admit_tasks_and_accept_is_idempotent(tmp_path):
    from karen.context.storage import Storage

    class Agent:
        def __init__(self):
            self.inputs = []
            self.waiting = asyncio.Event()

        async def advance(self, session, text, **kwargs):
            self.inputs.append((text, kwargs))
            await self.waiting.wait()

    storage = Storage(tmp_path / "memory")
    storage.initialize()
    seed(storage, [("提交报表", date(2026, 12, 4)), ("续借", None), ("跟进", None)])
    ids = {row["title"]: row["id"] for row in TodoStore(storage).open()}
    session = IntentSession(timezone=ZONE.key)
    task_store = TaskStore(tmp_path / "tasks")
    agent = Agent()
    manager = TaskManager(agent, store=task_store)
    todos = TodoConsole(storage, manager, session, clock=lambda: MORNING.astimezone(UTC))
    visible = []
    digest = asyncio.Event()

    def display(text):
        visible.append(text)
        if "今日待办" in text:
            digest.set()

    async def inputs():
        await asyncio.wait_for(digest.wait(), 2)
        assert not manager.tasks
        yield "/todo"
        yield f"/todo accept {ids['提交报表']}"
        yield f"/todo accept {ids['提交报表']}"
        yield f"/todo done {ids['续借']}"
        yield f"/todo dismiss {ids['跟进']}"
        yield "/new 普通用户原话"
        yield "/exit"

    commands = inputs()
    try:
        await run_console(manager, session, read_input=commands.__anext__, display=display, todos=todos)
        accepted = [line for line in visible if "待办已关联任务" in line]
        assert len(accepted) == 2 and accepted[0] == accepted[1]
        assert len(manager.tasks) == 2
        assert len(agent.inputs) == 2
        synthetic, raw = agent.inputs
        assert "提交报表" in synthetic[0] and "我会在2026-12-04完成提交报表。" in synthetic[0]
        assert "capture_todo" not in synthetic[1]
        assert raw[0] == "普通用户原话" and raw[1]["capture_todo"] is True
        assert [row["title"] for row in TodoStore(storage).open()] == ["提交报表"]

        restored = TaskManager(Agent(), store=task_store)
        retry = TodoConsole(storage, restored, session)
        assert await retry.handle(f"/todo accept {ids['提交报表']}") == accepted[0]
        assert len(restored.tasks) == 2
        await restored.close()
    finally:
        task_store.close()


def test_daily_notice_preserves_text_being_edited_in_real_terminal(tmp_path):
    import os
    import sys

    from test_cli import terminal_command

    script = tmp_path / "pty_cli.py"
    script.write_text("""
import asyncio
from datetime import datetime, UTC
from pathlib import Path
from dynamic_graph import FakeModelClient
from karen import cli
from karen.context.storage import Storage
from karen.task.todos import TodoConsole
from test_proactive_todos import seed

root = Path(__file__).parent

class Memory:
    storage = Storage(root / 'memory')

    async def start(self):
        self.storage.initialize()
        seed(self.storage, [('续借图书', None)])

    async def close(self):
        pass

class ControlledTodoConsole(TodoConsole):
    def __init__(self, storage, manager, session):
        super().__init__(storage, manager, session, clock=lambda: datetime(2026, 12, 4, 2, tzinfo=UTC))

    async def tick(self, notice):
        while not (root / 'show').exists():
            await asyncio.sleep(0.01)
        await super().tick(notice)

task_store = cli.TaskStore
cli.TaskStore = lambda _: task_store(root / 'tasks')
cli.create_schedules = lambda *args: None
cli.create_observer = cli.Observer
cli.create_memory = lambda *args, **kwargs: Memory()
cli.deepseek_client = lambda **kwargs: FakeModelClient()
cli.TodoConsole = ControlledTodoConsole
cli.main()

""")
    test_path = os.path.dirname(__file__)
    with terminal_command(
        [sys.executable, "-u", str(script), "--proactive-todos", "--timezone", ZONE.key],
        extra_env={"PYTHONPATH": test_path, "NO_COLOR": "1"},
    ) as (_, master, read_until, wait_for_exit):
        read_until(b"/help")
        os.write(master, b"/tod")
        read_until(b"/tod")
        (tmp_path / "show").touch()
        read_until("今日待办".encode())
        os.write(master, b"o\r")
        read_until("续借图书".encode())
        read_until("/todo accept".encode())
        read_until("续借图书".encode())
        os.write(master, b"/exit\r")
        assert wait_for_exit() == 0


def test_conditional_and_unverified_dates_remain_undated():
    from karen.context.todos import TodoChange, resolve_due

    text = "如果明天拿到样本，我会跟进样本位置。"
    item = event("conditional", text)
    change = TodoChange(action="add", quote=text, title="跟进样本位置")
    assert resolve_due(item, change) is None
    assert resolve_due(item, change.model_copy(update={
        "due": date(2026, 12, 5), "due_phrase": "后天",
    })) is None


def test_summary_drops_model_generated_date_next_to_relative_wording():
    from karen.context.todos import TodoChange, preserve_relative_summary_dates

    change = TodoChange(action="reschedule", quote=RESCHEDULE, title="提交报表", due_phrase="后天")
    text = "报表改到后天（2026-12-05，本地时间），原期限为 2026-12-01。"
    assert preserve_relative_summary_dates(text, RESCHEDULE, [change]) == (
        "报表改到后天，原期限为 2026-12-01。"
    )
    assert preserve_relative_summary_dates(text, "后天（2026-12-05）", [change]) == text


async def test_confirmed_todo_enters_normal_karen_execution_policy(tmp_path):
    from types import SimpleNamespace

    from dynamic_graph import GoalSpec, RunResult

    from karen import IntentRecognizer, Karen
    from karen.capabilities import all_capabilities_policy
    from karen.context.storage import Storage
    from karen.intent import InputRouting

    class Intent:
        prepare_session = staticmethod(IntentRecognizer.prepare_session)

        async def classify(self, session, text):
            return InputRouting(
                input_types=["task_request"], handling="assess", task_relation="new",
                reason="explicitly confirmed action",
            )

        async def advance(self, session, text, **kwargs):
            return session.model_copy(update={"goal": GoalSpec(objective=text)})

    calls = []

    async def run(**kwargs):
        calls.append(kwargs)
        return RunResult(
            run_id="test-run", execution_status="COMPLETED", output_complete=True,
            outputs={"answer": "已整理下一步"},
        )

    engine = SimpleNamespace(
        run=run, list_capabilities=list, config=SimpleNamespace(runs_dir=tmp_path / "runs"),
    )
    manager = TaskManager(Karen(intent=Intent(), engine=engine))
    storage = Storage(tmp_path / "memory")
    storage.initialize()
    seed(storage, [("提交报表", None)])
    todos = TodoConsole(storage, manager, IntentSession(timezone=ZONE.key))
    try:
        todo, = TodoStore(storage).open()
        assert await todos.handle("/todo") and not calls
        await todos.handle(f"/todo accept {todo['id']}")
        await manager.drain()
        submitted, = calls
        assert "我会提交报表。" in submitted["goal"].objective
        assert submitted["policy"] == all_capabilities_policy(engine)
        assert TodoStore(storage).open()[0]["state"] == "open"
    finally:
        await manager.close()
