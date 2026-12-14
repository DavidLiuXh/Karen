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


def test_iterm_rich_notice_is_written_only_to_the_shared_tty(monkeypatch):
    import os
    import pty
    from base64 import b64encode

    monkeypatch.setattr(desktop_notification, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.delenv("KAREN_ITERM_TURN_NOTIFICATIONS", raising=False)
    monkeypatch.setenv("TERM_PROGRAM", "iTerm.app")
    monkeypatch.setenv("ITERM_SESSION_ID", "local-fixture")
    for name in ("TMUX", "STY", "SSH_CONNECTION", "SSH_TTY"):
        monkeypatch.delenv(name, raising=False)

    master, slave = pty.openpty()
    other_master, other_slave = pty.openpty()
    try:
        stream = SimpleNamespace(fileno=lambda: slave)
        other = SimpleNamespace(fileno=lambda: other_slave)
        assert desktop_notification.iterm_turn_sender(stream, other) is None

        for name in ("TMUX", "STY", "SSH_CONNECTION", "SSH_TTY"):
            with monkeypatch.context() as env:
                env.setenv(name, "nested")
                assert desktop_notification.iterm_turn_sender(stream, stream) is None

        with monkeypatch.context() as env:
            env.setenv("KAREN_ITERM_TURN_NOTIFICATIONS", "0")
            assert desktop_notification.iterm_turn_sender(stream, stream) is None
        with monkeypatch.context() as env:
            env.setenv("KAREN_ITERM_TURN_NOTIFICATIONS", "1")
            assert desktop_notification.iterm_turn_sender(stream, stream) is not None
        with monkeypatch.context() as env:
            env.setenv("TERM_PROGRAM", "Apple_Terminal")
            assert desktop_notification.iterm_turn_sender(stream, stream) is None

        send = desktop_notification.iterm_turn_sender(stream, stream)
        assert send("x" * 1024, "Karen") is False
        text = "本轮需要审核;image=/tmp/fixture\x1b\\\n"
        assert send(text, "Karen") is True
        os.set_blocking(master, False)
        assert os.read(master, 2048) == (
            b"\x1b]1337;Notification=title=S2FyZW4=;message=" + b64encode(text.encode()) + b"\x1b\\"
        )
    finally:
        for fd in (master, slave, other_master, other_slave):
            os.close(fd)
