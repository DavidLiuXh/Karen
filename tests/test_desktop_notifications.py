"""Desktop reminder delivery must preserve terminal output and input responsiveness."""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from test_schedule import Agent

from karen import IntentSession
from karen.schedule import ScheduledTasks
from karen.schedule.contracts import ScheduleCommand, ScheduleRule
from karen.task import TaskManager, console, desktop_notification


async def test_due_reminder_delivers_desktop_and_terminal_without_waiting(tmp_path, monkeypatch):
    when = datetime(2026, 12, 3, 2, 30, tzinfo=UTC)
    now = when - timedelta(seconds=1)
    manager = TaskManager(Agent())
    session = IntentSession(timezone="Asia/Shanghai")
    schedules = ScheduledTasks(
        root_dir=tmp_path, manager=manager, session=session, model=None, clock=lambda: now,
    )
    started = asyncio.Event()
    release = asyncio.Event()
    desktop = []
    terminal = []

    async def notify(text, title):
        desktop.append((text, title))
        started.set()
        await release.wait()
        return False

    monkeypatch.setattr(console, "notify_desktop", notify)

    async def read_input():
        nonlocal now
        schedules.apply(ScheduleCommand(
            action="create", name="测试", prompt="切换窗口后也能提醒",
            rule=ScheduleRule(kind="once", at=when, timezone=session.timezone),
        ), is_reminder=True)
        now = when
        schedules.tick()
        schedules.tick()
        try:
            await asyncio.wait_for(started.wait(), timeout=1)
            assert any("切换窗口后也能提醒" in message for message in terminal)
            assert not manager.tasks
        finally:
            release.set()
        return "/exit"

    try:
        assert await console.run_console(
            manager, session, read_input=read_input, display=terminal.append, schedules=schedules,
        ) == 0
        assert len(desktop) == 1
        text, title = desktop[0]
        assert text in terminal and title == "Karen 定时提醒"
    finally:
        schedules.close()


async def test_macos_notification_passes_user_text_as_an_argument(monkeypatch):
    async def spawn(*args, **kwargs):
        assert args[:3] == ("/usr/bin/osascript", "-e", desktop_notification.SCRIPT)
        assert args[3:] == ("--", '引号 " 和换行\n保持原样', "Karen")
        assert 'sound name "Glass"' in args[2]

        async def wait():
            return 0

        return SimpleNamespace(wait=wait)

    monkeypatch.setattr(desktop_notification, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(desktop_notification.asyncio, "create_subprocess_exec", spawn)
    assert await desktop_notification.notify_desktop('引号 " 和换行\n保持原样', "Karen") is True
