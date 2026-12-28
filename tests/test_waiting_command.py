"""The waiting command is a read-only view of pending clarifications."""

from karen import IntentSession
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_task_storage import Agent


async def test_waiting_lists_open_clarification_after_restart_without_mutating_state(tmp_path):
    store = TaskStore(tmp_path)
    agent = Agent()
    manager = TaskManager(agent, store=store)
    template = IntentSession()
    waiting = manager.submit("clarify", template)
    closed = manager.submit("clarify", template)
    complete = manager.submit("done", template)
    await manager.drain()
    manager.finish(closed.task_id)
    await manager.close()
    store.close()

    store = TaskStore(tmp_path)
    try:
        manager = TaskManager(agent, store=store)
        interaction = TaskInteraction(manager, template)
        interaction.accept("/use " + complete.task_id)
        held = ("待关联内容", None, None)
        direct_reply = ("some prompt", "some recent reply")
        interaction.pending = held
        interaction._latest_direct_reply = direct_reply
        session = manager.tasks[waiting.task_id].session
        assert session is None  # The manager restores summaries before loading sessions.
        calls = len(agent.calls)
        before = [tuple(row) for row in store.summaries()]

        result = await interaction.accept_input("/waiting")

        assert waiting.task_id in result and "clarify" in result and "Which format?" in result
        assert closed.task_id not in result and complete.task_id not in result
        assert manager.tasks[waiting.task_id].session is session
        assert interaction.pending is held and interaction.focus == complete.task_id
        assert interaction.explicit_focus and interaction._latest_direct_reply is direct_reply
        assert len(agent.calls) == calls
        assert [tuple(row) for row in store.summaries()] == before
        assert interaction.submitted_task_id is None
        await manager.close()
    finally:
        store.close()


async def test_waiting_empty_invalid_and_other_states_not_listed():
    manager = TaskManager(Agent())
    interaction = TaskInteraction(manager, IntentSession())
    assert "当前没有等待回复的任务" in await interaction.accept_input("/waiting")
    assert "不接受参数" in await interaction.accept_input("/waiting all")
    assert "/waiting" in interaction.accept("/help")

    task = manager.submit("done", IntentSession())
    await manager.drain()
    for state in ("waiting_approval", "interrupted", "running", "queued", "failed"):
        task.state = state
        assert task.task_id not in await interaction.accept_input("/waiting")
    await manager.close()
