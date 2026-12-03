"""A plain reminder request reaches the CLI scheduler before graph planning."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from dynamic_graph.models.client import ModelResponse

from karen import IntentRecognizer, IntentSession, Karen
from karen.schedule import ScheduledTasks
from karen.task import TaskManager
from karen.task.interaction import TaskInteraction

FROZEN_TIME = datetime(2026, 12, 3, 1, 53, tzinfo=UTC)
REMINDER_REQUEST = "今天10点半时提醒我作力量训练。"


async def test_natural_reminder_is_persisted_and_notifies_without_graph(tmp_path):
    class Model:
        def __init__(self):
            self.calls = []

        async def generate(self, request):
            self.calls.append(request.role)
            if request.role == "intent_router":
                return ModelResponse({
                    "input_types": ["task_request"], "handling": "assess",
                    "task_relation": "new", "reason": "Explicit future notification",
                    "schedule_reminder": True,
                })
            assert request.role == "schedule_command"
            return ModelResponse({
                "action": "create", "name": "力量训练", "prompt": "做力量训练",
                "rule": {"kind": "once", "timezone": "Asia/Shanghai", "at": "2026-12-03T10:30:00+08:00"},
            })

    now = FROZEN_TIME
    model = Model()
    engine = SimpleNamespace(list_capabilities=list)
    agent = Karen(intent=IntentRecognizer(model), engine=engine)
    manager = TaskManager(agent)
    session = IntentSession(timezone="Asia/Shanghai")
    service = ScheduledTasks(
        root_dir=tmp_path, manager=manager, session=session, model=model, clock=lambda: now,
    )
    notices = []
    service.notification = notices.append
    agent.schedule_reminder = service.create_reminder
    await service.start()
    try:
        interaction = TaskInteraction(manager, session, allow_reminders=True)
        await interaction.accept_input(REMINDER_REQUEST, received_at=now)
        await manager.drain()
        event = manager.events.get_nowait()
        assert event.state == "completed" and event.turn.result is None
        assert "已保存" in event.turn.response and "10:30" in event.turn.response
        assert len(service.entries) == 1 and notices == []
        await service.stop()
        service.close()
        await service.start()
        await service.stop()
        now = datetime(2026, 12, 3, 2, 30, tzinfo=UTC) - timedelta(seconds=1)
        service.tick()
        assert notices == []
        now += timedelta(seconds=1)
        service.tick()
        service.tick()
        assert len(notices) == 1 and "做力量训练" in notices[0]
        assert len(manager.tasks) == 1
        assert model.calls == ["intent_router", "schedule_command"]
    finally:
        await service.stop()
        service.close()
        await manager.close()
