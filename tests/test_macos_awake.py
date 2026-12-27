"""Exercise the actual task turn lifecycle and the bounded macOS helper command."""

import asyncio
from types import SimpleNamespace

import pytest
from dynamic_graph.contracts import Diagnostic
from test_task_manager import Agent, next_state

from karen import IntentSession
from karen.message import messages
from karen.model.response import _diagnostic_message
from karen.task import TaskManager, macos_awake


class Process:
    active = False

    def __init__(self):
        self.active = True

    def poll(self):
        return None if self.active else 0

    def terminate(self):
        self.active = False

    def wait(self, *, timeout):
        assert not self.active
        assert timeout > 0


@pytest.fixture
def assertions(monkeypatch):
    processes = []
    monkeypatch.setattr(macos_awake, "sys", SimpleNamespace(platform="darwin"))

    def spawn(args, **kwargs):
        assert args == [
            "/usr/bin/caffeinate", "-i", "-s", "-t", "900", "-w", str(macos_awake.os.getpid())
        ]
        assert kwargs["start_new_session"] is True
        process = Process()
        processes.append(process)
        return process

    monkeypatch.setattr(macos_awake.subprocess, "Popen", spawn)
    return processes


async def test_only_active_turns_hold_power_assertions(assertions):
    class GuardedAgent(Agent):
        async def advance(self, session, text, **kwargs):
            assert assertions[-1].active
            return await super().advance(session, text, **kwargs)

    agent = GuardedAgent()
    manager = TaskManager(agent, keep_awake=True, max_concurrent=1)
    session = IntentSession()
    try:
        assert not assertions
        task = manager.submit("running", session)
        waiting = manager.submit("clarify", session)
        async with asyncio.timeout(2):
            while agent.active != 1:
                await asyncio.sleep(0)
        assert len(assertions) == 1 and assertions[0].active
        assert waiting.state == "queued"
        manager.cancel(task.task_id)
        await next_state(manager, "waiting")
        assert len(assertions) == 2 and not any(x.active for x in assertions)
        agent.release.set()
        manager.submit("clarification answer", session, task_id=waiting.task_id)
        await next_state(manager, "completed")
        assert len(assertions) == 3 and not any(x.active for x in assertions)
        manager.submit("fail", session)
        await next_state(manager, "failed")
        assert len(assertions) == 4 and not any(x.active for x in assertions)
    finally:
        await manager.close()


@pytest.mark.parametrize("enabled,platform", [(False, "darwin"), (True, "linux")])
def test_disabled_or_non_macos_does_not_start_helper(assertions, monkeypatch, enabled, platform):
    monkeypatch.setattr(macos_awake, "sys", SimpleNamespace(platform=platform))
    with macos_awake.keep_macos_awake(enabled, None):
        assert not assertions


async def test_helper_launch_failure_does_not_fail_user_task(assertions, monkeypatch):
    def unavailable(*args, **kwargs):
        raise FileNotFoundError(2, "unavailable")

    monkeypatch.setattr(macos_awake.subprocess, "Popen", unavailable)
    agent = Agent()
    manager = TaskManager(agent, keep_awake=True)
    try:
        agent.release.set()
        manager.submit("request", IntentSession())
        await next_state(manager, "completed")
    finally:
        await manager.close()


def test_planner_timeout_has_actionable_text_without_guessing_provider_fault():
    diagnostic = Diagnostic(code="MODEL_TIMEOUT", message="Execution-plan model timed out", phase="planning")
    assert _diagnostic_message(diagnostic) == messages.PLANNER_MODEL_TIMEOUT
    assert "没有开始执行工具" in _diagnostic_message(diagnostic)
