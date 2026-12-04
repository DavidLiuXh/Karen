"""Explicit local plus Weixin reminders use the scheduler and the existing outbox."""

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from dynamic_graph.models.client import ModelResponse
from test_weixin_channel import credentials, incoming, store  # noqa: F401

from karen import IntentRecognizer, IntentSession, Karen
from karen.channels.weixin.service import WeixinChannel
from karen.intent.recognizer import Message
from karen.observability import Observer
from karen.schedule import ScheduledTasks
from karen.task import TaskManager

INPUT = "今天16点时提醒我喝水，同时通过微信提醒我。"
NOW = datetime(2026, 12, 3, 7, 52, tzinfo=UTC)


async def test_reminder_followup_routes_to_local_and_bound_weixin(tmp_path, store, credentials):  # noqa: F811
    class Model:
        def __init__(self):
            self.roles = []

        async def generate(self, request):
            self.roles.append(request.role)
            if request.role == "intent_router":
                return ModelResponse({
                    "input_types": ["task_request", "task_control"], "handling": "assess",
                    "task_relation": "continue", "schedule_reminder": True,
                    "reason": "Standalone reminder request restated in a follow-up",
                })
            assert request.role == "schedule_command"
            return ModelResponse({
                "action": "create", "name": "喝水", "prompt": "喝水", "notify_weixin": True,
                "rule": {"kind": "once", "at": "2026-12-03T16:00:00+08:00",
                         "timezone": "Asia/Shanghai"},
            })

    web = WeixinChannel(
        agent=None, client=None, store=store, credentials=credentials,
        initial_session=IntentSession(timezone="Asia/Shanghai"), observer=Observer(),
    )
    model = Model()
    session = IntentSession(timezone="Asia/Shanghai", messages=(
        Message(role="user", content="请提醒我喝水。"),
        Message(role="assistant", content="请告知提醒时间。"),
    ))
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=list))
    manager = TaskManager(agent)
    now = NOW
    scheduler = ScheduledTasks(
        root_dir=tmp_path / "cli-schedules", manager=manager, session=session,
        model=model, clock=lambda: now,
    )
    notices = []
    scheduler.notification = notices.append
    agent.schedule_reminder = scheduler.create_reminder
    await scheduler.start()
    try:
        absent = await agent.advance(session, INPUT, received_at=now, continue_task=True, allow_reminder=True)
        assert "karen --cli --wechat" in absent.response and not scheduler.entries
        scheduler.weixin_ready = store.has_reminder_context
        scheduler.weixin_reminder = web.queue_reminder
        awaiting = await agent.advance(session, INPUT, received_at=now, continue_task=True, allow_reminder=True)
        assert "微信私聊" in awaiting.response and not scheduler.entries

        store.accept({"msgs": [incoming(identifier=1)]}, credentials.owner_id)
        accepted = await agent.advance(session, INPUT, received_at=now, continue_task=True, allow_reminder=True)
        assert "已保存" in accepted.response and "本人微信" in accepted.response
        entry, = scheduler.entries.values()
        assert entry.reminder_request_id == accepted.session.request_id != session.request_id
        assert entry.next_run == NOW + timedelta(minutes=8)
        await scheduler.stop()
        scheduler.close()
        await scheduler.start()
        assert store.next_output() is None
        now += timedelta(minutes=8)
        scheduler.tick()
        scheduler.tick()
        assert len(notices) == 1 and "喝水" in notices[0]
        queued = store.next_output()
        assert json.loads(queued["message"])["context_token"] == "context-1"
        assert "喝水" in json.loads(queued["item"])["text_item"]["text"]
        assert model.roles == ["intent_router", "schedule_command"] * 3
    finally:
        await scheduler.stop()
        scheduler.close()
        await manager.close()
