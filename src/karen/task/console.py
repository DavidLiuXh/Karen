"""Read new CLI input while completed task events are delivered independently."""

import asyncio
import json
import sqlite3

from ..context.todos import TODO_USER_INPUT, TodoStore
from ..message import messages
from ..model.response import format_task_event
from .desktop_notification import notify_desktop
from .interaction import TaskInteraction


async def run_console(
    manager, session, *, read_input, display, json_output=False, schedules=None,
    todos=None, discovery=None, on_task_accepted=None, on_task_finished=None, display_task=None,
    on_focus_changed=None, display_reply=None, desktop_turn_notifications=False,
    terminal_turn_sender=None,
):
    interaction = TaskInteraction(manager, session, allow_reminders=schedules is not None)
    exit_code = 0

    async def deliver():
        nonlocal exit_code
        while True:
            event = await manager.events.get()
            try:
                if on_task_finished is not None:
                    on_task_finished(event.task_id)
                if schedules is not None:
                    schedules.record_event(event)
                text = format_task_event(event, json_output=json_output)
                files = manager.delivery_lines(event.deliverables) if display_task is None or json_output else []
                schedule = schedules.for_task(event.task_id) if schedules is not None else None
                if json_output:
                    payload = {
                        "type": "task",
                        "task_id": event.task_id,
                        "turn_id": event.turn_id,
                        "state": event.state,
                        "answer": text,
                    }
                    if files:
                        payload["deliveries"] = files
                    if event.state == "waiting_approval":
                        payload["approval"] = event.approval
                    elif event.turn is not None and event.turn.result is not None:
                        payload["result"] = event.turn.result.model_dump(mode="json")
                    if schedule is not None:
                        payload["schedule_id"] = schedule.schedule_id
                    display(json.dumps(payload, ensure_ascii=False), json_output=True)
                elif display_task is not None:
                    display_task(
                        event, text, title=manager.tasks[event.task_id].title,
                        deliveries=manager.delivery_items(event.deliverables),
                        schedule=messages.SCHEDULE_EVENT.format(schedule_id=schedule.schedule_id, name=schedule.name, text="").strip() if schedule else None,
                    )
                else:
                    output = messages.TASK_EVENT.format(
                        task_id=event.task_id, state=messages.TASK_STATE_LABELS[event.state],
                        text="\n".join((text, *files)),
                    )
                    if schedule is not None:
                        output = messages.SCHEDULE_EVENT.format(
                            schedule_id=schedule.schedule_id, name=schedule.name, text=output,
                        )
                    display(output)
                if schedule is None:
                    notify_turn(event.state, task_id=event.task_id)
                turn = event.turn
                if (event.state != "waiting_approval" and turn is not None
                        and (turn.response is not None or turn.result is not None)):
                    warnings = (
                        *turn.memory_warnings,
                        *manager.agent.record_response(turn.session, text, trace_id=turn.trace_id),
                    )
                    for warning in dict.fromkeys(warnings):
                        notice(messages.MEMORY_WRITE_FAILED.format(warning=warning))
                if event.state == "failed":
                    exit_code = 1
            finally:
                manager.events.task_done()

    async def flush_events():
        joined = asyncio.create_task(manager.events.join())
        try:
            done, _ = await asyncio.wait({joined, consumer}, return_when=asyncio.FIRST_COMPLETED)
            if consumer in done:
                await consumer
            await joined
        finally:
            joined.cancel()
            await asyncio.gather(joined, return_exceptions=True)

    consumer = asyncio.create_task(deliver())
    todo_runner = None
    discovery_runner = None
    desktop_notifications = set()
    try:

        def notice(text):
            if json_output:
                display(
                    json.dumps({"type": "notice", "message": text}, ensure_ascii=False),
                    json_output=True,
                )
            else:
                display(text)

        async def send_desktop(text, title, failure_event):
            try:
                result = await notify_desktop(text, title)
            except TimeoutError:
                result = False
            if result is False:
                manager.observer.emit(failure_event, status="failed")

        def queue_desktop(text, title, *, failure_event):
            pending = asyncio.create_task(send_desktop(text, title, failure_event))
            desktop_notifications.add(pending)
            pending.add_done_callback(desktop_notifications.discard)

        def desktop_notice(text, *, title, failure_event):
            notice(text)
            queue_desktop(text, title, failure_event=failure_event)

        def notify_turn(state, *, task_id=None):
            if not desktop_turn_notifications or json_output:
                return
            text = messages.TURN_DESKTOP_OUTCOMES.get(state)
            if text is None:
                return
            if task_id:
                text = messages.TURN_DESKTOP_TASK.format(task_id=task_id, text=text)
            if terminal_turn_sender is not None and terminal_turn_sender(text, messages.CLI_REPLY_TITLE):
                return
            queue_desktop(text, messages.CLI_REPLY_TITLE, failure_event="task.desktop_notification_failed")

        if schedules is not None:
            schedules.notification = lambda text: desktop_notice(
                text, title=messages.SCHEDULE_DESKTOP_TITLE,
                failure_event="schedule.desktop_notification_failed",
            )
            storage = getattr(getattr(manager.agent, "memory", None), "storage", None)
            if storage is not None:
                schedules.close_reminder_todo = TodoStore(storage).dismiss_reminder
            manager.agent.schedule_reminder = schedules.create_reminder
            try:
                await schedules.start()
            except (OSError, ValueError, sqlite3.Error):
                notice(messages.SCHEDULE_START_FAILED)
                return 1
        notice(messages.CLI_WELCOME if display_task is not None else messages.TASK_HELP)
        if todos is not None:
            todo_runner = asyncio.create_task(todos.run(notice))
        if discovery is not None:
            async def deliver_discovery_desktop(text):
                return await notify_desktop(text, messages.PROACTIVE_DESKTOP_TITLE)

            discovery_runner = asyncio.create_task(discovery.run(notice, desktop=deliver_discovery_desktop))
        while True:
            reader = asyncio.create_task(read_input())
            try:
                watched = {reader, consumer}
                if schedules is not None:
                    watched.add(schedules.runner)
                done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                for task in done - {reader}:
                    await task
                text = await reader
            except EOFError:
                if schedules is not None:
                    await schedules.stop()
                await manager.drain()
                await flush_events()
                return exit_code
            finally:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)
            if text.strip() == "/exit":
                if schedules is not None:
                    await schedules.stop()
                await manager.close()
                await flush_events()
                return exit_code
            response = await schedules.handle(text) if schedules is not None else None
            if response is None and text.split()[:1] == ["/discover"]:
                if discovery is None:
                    response = messages.PROACTIVE_DISABLED
                else:
                    try:
                        response = discovery.handle(text)
                    except (OSError, sqlite3.Error):
                        response = messages.PROACTIVE_UNAVAILABLE
            if response is None and text.split()[:1] == ["/todo"]:
                response = await todos.handle(text) if todos is not None else messages.TODO_DISABLED
            if response is None:
                pending_before = interaction.pending
                response = await interaction.accept_input(
                    text, **({"source": TODO_USER_INPUT} if todos is not None else {}),
                )
                if text.strip() == "/help" and todos is not None:
                    response += "\n" + messages.TODO_USAGE
                if text.strip() == "/help" and discovery is not None:
                    response += "\n" + messages.PROACTIVE_USAGE
                if on_focus_changed is not None:
                    on_focus_changed(interaction.focus)
                turn = interaction.conversation_turn
                if turn is not None:
                    if json_output:
                        display(json.dumps({"type": "reply", "answer": response}, ensure_ascii=False), json_output=True)
                    else:
                        (display_reply or display)(response)
                    warnings = (*turn.memory_warnings, *manager.agent.record_response(
                        turn.session, response, trace_id=turn.trace_id,
                    ))
                    for warning in dict.fromkeys(warnings):
                        notice(messages.MEMORY_WRITE_FAILED.format(warning=warning))
                elif on_task_accepted is not None and interaction.submitted_task_id is not None:
                    on_task_accepted(interaction.submitted_task_id)
                else:
                    notice(response)
                if interaction.conversation_state is not None:
                    notify_turn(interaction.conversation_state)
                elif interaction.pending is not None and interaction.pending is not pending_before:
                    notify_turn("waiting")
            else:
                notice(response)
            # Fairness also matters for redirected input that returns without yielding.
            await asyncio.sleep(0)
    finally:
        runners = [runner for runner in (todo_runner, discovery_runner) if runner is not None]
        for runner in runners:
            runner.cancel()
        await asyncio.gather(*runners, return_exceptions=True)
        if schedules is not None:
            await schedules.stop()
        if desktop_notifications:
            await asyncio.gather(*desktop_notifications)
        await manager.close()
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
