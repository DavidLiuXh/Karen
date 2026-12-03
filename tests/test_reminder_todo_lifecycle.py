"""A fired reminder only dismisses todos from its original request."""

from datetime import UTC, datetime, timedelta

from test_proactive_todos import event

from karen import IntentSession
from karen.context.storage import Storage
from karen.context.todos import TodoChange, TodoStore
from karen.intent import InputRouting
from karen.schedule import ScheduledTasks
from karen.schedule.contracts import ScheduleCommand, ScheduleRule
from karen.task import TaskManager
from karen.task.storage import TaskStore


async def test_only_one_time_reminder_dismisses_source_todos_and_closes_late_extraction(tmp_path):
    now = datetime(2026, 12, 3, 2, tzinfo=UTC)
    when = now + timedelta(minutes=30)
    session = IntentSession(timezone="Asia/Shanghai")
    storage = Storage(tmp_path / "memory")
    storage.initialize()
    todos = TodoStore(storage)
    manager = TaskManager(None)
    schedules = ScheduledTasks(
        root_dir=tmp_path / "schedule", manager=manager, session=session,
        model=None, clock=lambda: now,
    )
    notices = []
    schedules.notification = notices.append
    schedules.close_reminder_todo = todos.dismiss_reminder

    def add_todo(key, sequence, *, request_id=None):
        item = event(key, "提醒我提交报表。").model_copy(
            update={"request_id": request_id or key, "occurred_at": now},
        )
        storage.append(item, sequence, now)
        with storage.connection() as conn:
            TodoStore.apply(conn, item, [
                TodoChange(action="add", title="提交报表", quote=item.payload["content"]),
            ], now)

    await schedules.start()
    try:
        for key, rule in (
            ("once", ScheduleRule(kind="once", timezone=session.timezone, at=when)),
            ("daily", ScheduleRule(kind="daily", timezone=session.timezone, time="10:30")),
            ("late", ScheduleRule(kind="once", timezone=session.timezone, at=when)),
        ):
            schedules.apply(ScheduleCommand(
                action="create", name=key, prompt="提交报表", rule=rule,
            ), is_reminder=True, reminder_request_id=key)
        add_todo("once", 1)
        add_todo("daily", 2)
        add_todo("unrelated", 3)
        now = when
        schedules.tick()
        assert len(notices) == 3
        add_todo("late-event", 4, request_id="late")
        assert {row["event_id"] for row in todos.open()} == {"daily", "unrelated"}
    finally:
        await schedules.stop()
        schedules.close()
        await manager.close()


async def test_legacy_receipt_recovers_exact_request_and_replays_unapplied_cleanup(tmp_path):
    now = datetime(2026, 12, 3, 2, tzinfo=UTC)
    when = now + timedelta(minutes=30)
    session = IntentSession(timezone="Asia/Shanghai")
    task_store = TaskStore(tmp_path / "tasks")
    manager = TaskManager(None, store=task_store)
    schedules = ScheduledTasks(
        root_dir=tmp_path / "schedule", manager=manager, session=session,
        model=None, clock=lambda: now,
    )
    schedules.notification = lambda _message: None
    await schedules.start()
    try:
        receipt = schedules.apply(ScheduleCommand(
            action="create", name="测试", prompt="提交报表",
            rule=ScheduleRule(kind="once", timezone=session.timezone, at=when),
        ), is_reminder=True)
        _entry, = schedules.entries.values()
        saved = session.model_copy(update={
            "reply": receipt,
            "routing": InputRouting(
                input_types=["task_request"], handling="assess", task_relation="new",
                reason="explicit reminder", schedule_reminder=True,
            ),
        })
        task_store.enqueue("task", "测试", saved, "turn", "提醒我提交报表", now, 1)
        now = when
        schedules.tick()
        assert _entry.reminder_request_id is None
        await schedules.stop()
        schedules.close()

        recovered = []
        schedules.close_reminder_todo = recovered.append
        await schedules.start()
        restored, = schedules.entries.values()
        assert restored.reminder_request_id == session.request_id
        assert restored.reminder_fired is True
        assert recovered == [session.request_id]
    finally:
        await schedules.stop()
        schedules.close()
        await manager.close()
        task_store.close()
