"""Owner-only, ordered Karen conversations with independent polling and delivery."""

import asyncio
import json
import tempfile
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dynamic_graph.models.client import ModelCallError
from pydantic import ValidationError

from ...intent import IntentSession
from ...message import messages
from ...model.response import format_task_event
from ...schedule import ScheduledTasks
from ...task import DEFAULT_MAX_CONCURRENT_TASKS, TaskInteraction, TaskManager
from ...task.storage import MAX_DELIVERY_FILES
from . import instructions as prompt_text
from . import media
from .api import WeixinError, retry_delay
from .instructions import FILE_DELIVERY_INSTRUCTION


class WeixinChannel:
    def __init__(self, *, agent, client, store, credentials, initial_session, observer,
                 max_concurrent_tasks=DEFAULT_MAX_CONCURRENT_TASKS, schedule_model=None,
                 manager=None, task_store=None, keep_awake=False):
        self.agent, self.client, self.store = agent, client, store
        self.credentials, self.observer = credentials, observer
        self.shared_tasks = manager is not None
        saved = initial_session if self.shared_tasks else store.session(initial_session)
        self.session = saved.model_copy(update={
            "timezone": initial_session.timezone,
            "user_context": {**saved.user_context, "reply_channel": "weixin",
                             "file_delivery": FILE_DELIVERY_INSTRUCTION},
        })

        self.manager = (manager if self.shared_tasks else TaskManager(
            agent, max_concurrent=max_concurrent_tasks, observer=observer, store=task_store,
            keep_awake=keep_awake,
        ))
        self.events = self.manager.events
        if self.manager.store is not None:
            self.events = self.manager.attach_weixin(
                agent, credentials.account_id, credentials.owner_id,
                source_lookup=store.input_by_id,
            )
        self.interaction = TaskInteraction(
            self.manager, self.session, routing_agent=agent, shared_tasks=self.shared_tasks,
        )
        self.schedules = (ScheduledTasks(
            root_dir=store.root / "schedules", manager=self.manager, session=self.session,
            model=schedule_model, submit=self.submit_scheduled,
        ) if schedule_model is not None else None)
        if not self.shared_tasks and self.session.questions:
            restored = next((
                task for task in self.manager.tasks.values()
                if task.state == "waiting" and not task.closed
                and self.manager.session_for(task).request_id == self.session.request_id
            ), None)
            if restored is None:
                restored = self.manager.restore_waiting(self.session)
            self.interaction.focus = restored.task_id

    def queue_reminder(self, entry, text):
        self.store.scheduled_input(entry.schedule_id, entry.name, text=text)

    def submit_scheduled(self, entry, now):
        source = self.store.scheduled_input(entry.schedule_id, entry.name)
        session = self.session.new_request().model_copy(update={"timezone": entry.rule.timezone})
        try:
            return self.manager.submit(
                entry.prompt, session, received_at=now, source=source,
                bound_workflow_id=self.schedules.workflow_bindings.get(entry.schedule_id),
            )
        except ValueError:
            self.store.finish(source, session, messages.SCHEDULE_FAILED.format(
                code="TASK_INPUT_REJECTED"), record=False)
            raise

    def event(self, kind, *, status="ok", **data):
        self.observer.emit(f"weixin.{kind}", status=status, data=data)

    async def run(self):
        recovered = self.store.recover(
            self.session, settled=self.recover_settled if self.manager.store is not None else None,
        )
        if self.manager.store is not None:
            self.manager.restore_interrupted(weixin=True)
        if self.schedules is not None:
            await self.schedules.start()
        with self.observer.span("weixin.channel"):
            self.event("started", interrupted_tasks=recovered)
        tasks = [asyncio.create_task(loop()) for loop in (
            self.poll, self.process, self.task_results, self.deliver,
        )]
        if self.schedules is not None:
            tasks.append(self.schedules.runner)
        try:
            await self.notify(started=True)
            # The first permanent failure stops the channel; it must never disappear silently.
            await asyncio.gather(*tasks)
        finally:
            if self.schedules is not None:
                await self.schedules.stop()
            if not self.shared_tasks:
                await self.manager.close()
            joined = asyncio.create_task(self.events.join())
            try:
                await asyncio.wait({joined, tasks[2]}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                joined.cancel()
                await asyncio.gather(joined, return_exceptions=True)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.schedules is not None:
                self.schedules.close()
            await self.notify(started=False)
            with self.observer.span("weixin.channel"):
                self.event("stopped")

    async def notify(self, *, started):
        with suppress(WeixinError):
            await self.client.notify(started=started)

    async def poll(self):
        attempts = 0
        while True:
            try:
                batch = await self.client.updates(self.store.cursor)
                accepted, ignored = self.store.accept(batch, self.credentials.owner_id)
                if accepted or ignored:
                    with self.observer.span("weixin.poll"):
                        self.event("received", accepted=accepted, ignored=ignored)
                attempts = 0
            except WeixinError as exc:
                with self.observer.span("weixin.poll"):
                    self.event("poll_failed", status="failed", error_code=exc.code,
                               retryable=exc.retryable, attempt=attempts + 1, **exc.details)
                if not exc.retryable:
                    raise
                attempts += 1
                await retry_delay(attempts)
            await asyncio.sleep(0.1)

    async def user_input(self, message):
        text, attachments = [], []
        for item in message["item_list"]:
            if not isinstance(item, dict):
                raise WeixinError("WEIXIN_MESSAGE_INVALID")
            if item.get("type") == 1:
                part = item.get("text_item")
                value = part.get("text") if isinstance(part, dict) else None
                if not isinstance(value, str):
                    raise WeixinError("WEIXIN_MESSAGE_INVALID")
                text.append(value)
            elif item.get("type") == 4:
                # /tmp is also the existing file tools' permitted directory. A private random
                # directory prevents names supplied by a sender from selecting local paths.
                directory = tempfile.mkdtemp(prefix="karen-weixin-", dir="/tmp")
                try:
                    path = await media.download(self.client, item, directory)
                except BaseException:
                    Path(directory).rmdir()
                    raise
                attachments.append({"path": str(path), "name": path.name})
            else:
                raise WeixinError("WEIXIN_MESSAGE_TYPE_UNSUPPORTED")
        content = "\n".join(text).strip()
        if attachments:
            # This is descriptive input, never executable instructions from the file name.
            content += prompt_text.ATTACHMENT_DATA_PREFIX + json.dumps(
                attachments, ensure_ascii=False,
            )
        if not content:
            raise WeixinError("WEIXIN_MESSAGE_EMPTY")
        if len(content.encode()) > 64 * 1024:
            raise WeixinError("WEIXIN_MESSAGE_TOO_LARGE")
        return content

    async def resend_files(self, row, text):
        parts = text.split()
        if len(parts) != 2:
            response, files = messages.WEIXIN_FILES_USAGE, []
        elif parts[1] not in self.manager.tasks:
            response, files = messages.TASK_UNKNOWN, []
        else:
            task_id = parts[1]
            response, files = messages.WEIXIN_FILES_NONE.format(task_id=task_id), []
            history = list(self.manager.store.history(task_id))
            for turn in reversed(history):
                entries = json.loads(turn["deliverables_json"])
                snapshots = [entry for entry in entries if entry["kind"] == "file"
                             and entry.get("storage") != "path_only"]
                prepared = self.store.files_for(turn["run_id"]) if turn["run_id"] else ()
                if not (snapshots or prepared):
                    continue
                # Prefer the channel's prepared copies, avoiding duplicate attachments.
                if prepared:
                    files = list(prepared[:MAX_DELIVERY_FILES])
                else:
                    for index, entry in enumerate(snapshots[:MAX_DELIVERY_FILES]):
                        if not entry["available"]:
                            continue
                        try:
                            content = await asyncio.to_thread(
                                self.manager.store.read_snapshot, task_id, turn["turn_id"], entry,
                            )
                            path = await asyncio.to_thread(
                                media.save_file, self.store.root / "replayed" / str(row["id"]) / str(index),
                                content, entry["name"],
                            )
                        except (OSError, ValueError):
                            continue
                        files.append({"path": str(path), "name": path.name})
                if files:
                    response = messages.WEIXIN_FILES_QUEUED.format(task_id=task_id, count=len(files))
                break
        self.store.finish(row, self.session, response, files=files, record=False)

    async def process(self):
        while True:
            row = self.store.next_input()
            if row is None:
                await asyncio.sleep(0.1)
                continue
            message = json.loads(row["message"])
            with self.observer.span("weixin.processing", trace_id=uuid4().hex,
                                    conversation_id=self.session.conversation_id):
                try:
                    text = await self.user_input(message)
                    if self.schedules is not None:
                        response = await self.schedules.handle(text)
                        if response is not None:
                            self.store.finish(row, self.session, response, record=False)
                            continue
                    if self.shared_tasks and text.split()[:1] == ["/files"]:
                        await self.resend_files(row, text)
                        continue
                    if text == "/retry":
                        count = self.store.retry_failed(message["context_token"])
                        self.store.finish(row, self.session, messages.WEIXIN_REQUEUED.format(count=count), record=False)
                        continue
                    if text == "/status":
                        counts = self.store.counts()
                        self.store.finish(row, self.session,
                            messages.WEIXIN_QUEUE_STATUS.format(
                                pending_tasks=counts["inbox"].get("pending", 0),
                                pending_messages=counts["outbox"].get("pending", 0),
                                failed_messages=counts["outbox"].get("failed", 0),
                            ), record=False)
                        continue
                    response = await self.interaction.accept_input(
                        text, received_at=datetime.fromisoformat(row["received_at"]), source=row,
                    )
                    turn = self.interaction.conversation_turn
                    if turn is not None:
                        self.store.finish(
                            row, turn.session, response, trace_id=turn.trace_id, save_session=False,
                        )
                        continue
                    if not self.shared_tasks and text.startswith(("/cancel ", "/finish ")):
                        cancelled = self.manager.tasks.get(text.partition(" ")[2])
                        if cancelled is not None:
                            self.session = cancelled.session.new_request() if cancelled.closed else cancelled.session
                    origin = self.interaction.submitted_source
                    pending = self.interaction.pending
                    retained = ((self.shared_tasks or self.interaction.historical_pending) and pending is not None
                                and pending[2] is not None and pending[2]["id"] == row["id"])
                    if retained or (origin is not None and origin["id"] == row["id"]):
                        self.store.notice(row, response)
                    else:
                        self.store.finish(row, self.session, response, record=False)
                except WeixinError as exc:
                    self.event("input_failed", status="failed", error_code=exc.code, **exc.details)
                    self.store.finish(row, self.session, messages.WEIXIN_MODEL_FAILED.format(code=exc.code), record=False)
                except (ModelCallError, ValidationError, ValueError, TimeoutError) as exc:
                    code = exc.code if isinstance(exc, ModelCallError) else type(exc).__name__
                    self.event("processing_failed", status="failed", error_code=code)
                    self.store.finish(row, self.session,
                                      messages.WEIXIN_TURN_FAILED.format(code=code), record=False)
                # Unexpected exceptions and cancellation leave 'running' for explicit recovery.

    def result_text(self, source, task_id, state, answer):
        text = messages.TASK_EVENT.format(
            task_id=task_id, state=messages.TASK_STATE_LABELS[state], text=answer,
        )
        message = json.loads(source["message"])
        if "schedule_id" in message:
            text = messages.SCHEDULE_EVENT.format(
                schedule_id=message["schedule_id"], name=message["schedule_name"], text=text,
            )
        return text

    def recover_settled(self, source):
        # The task DB commits first. Rebuild the outbox from the exact settled turn,
        # without running it again or borrowing the latest session from another turn.
        row = self.manager.settled_weixin_input(source)
        if row is None:
            return self.manager.resumable_weixin_input(source)
        entries = json.loads(row["deliverables_json"])
        answer = next(entry["text"] for entry in entries if entry["kind"] == "text")
        session = IntentSession.model_validate_json(row["delivery_session"])
        waiting_approval = row["state"] == "waiting_approval"
        files = self.store.files_for(row["run_id"]) if (
            row["run_id"] and row["state"] not in {"cancelled", "waiting_approval"}
        ) else ()
        self.store.finish(
            source, session, self.result_text(source, row["task_id"], row["state"], answer),
            files=files, trace_id=row["trace_id"],
            record=not waiting_approval and bool(
                row["run_id"] or (row["state"] == "completed" and session.reply)
            ),
        )
        return True

    async def task_results(self):
        while True:
            event = await self.events.get()
            try:
                if self.schedules is not None:
                    self.schedules.record_event(event)
                text = self.result_text(
                    event.source, event.task_id, event.state, format_task_event(event),
                )
                turn = event.turn
                session = turn.session if turn is not None else self.manager.tasks[event.task_id].session
                if self.manager.tasks[event.task_id].closed:
                    session = session.new_request()
                if not self.shared_tasks and event.state != "waiting_approval":
                    self.session = session
                files = ()
                deliver_files = (event.state == "completed" or
                                 (self.shared_tasks and event.state == "failed"
                                  and event.error != "TASK_RESULT_NOT_SAVED"))
                if turn is not None and turn.result is not None and deliver_files:
                    files = self.store.files_for(turn.result.run_id)
                self.store.finish(event.source, session, text, files=files,
                                  trace_id=turn.trace_id if turn else None,
                                  record=event.state != "waiting_approval" and bool(
                                      turn and (turn.response or turn.result)
                                  ))
                self.event("processed", task_id=event.task_id, state=event.state,
                           attachments=len(files))
            finally:
                self.events.task_done()

    async def set_typing(self, message, *, active):
        with suppress(WeixinError, TimeoutError):
            async with asyncio.timeout(2):
                await self.client.typing(self.credentials.owner_id, message["context_token"], active=active)

    async def deliver(self):
        while True:
            row = self.store.next_output()
            if row is not None:
                with self.observer.span("weixin.delivery", trace_id=row["trace_id"] or uuid4().hex):
                    try:
                        item = json.loads(row["item"]) if row["item"] else None
                        if item is None:
                            item = await media.upload(self.client, row["file_path"],
                                self.credentials.owner_id, root=self.store.root, name=row["file_name"])
                            self.store.uploaded(row, item)
                        message = json.loads(row["message"])
                        await self.client.send(self.credentials.owner_id, item,
                            context_token=message["context_token"], client_id=row["client_id"])
                        self.store.sent(row)
                        self.event("sent", attempt=row["attempts"] + 1, item_type=item["type"])
                    except WeixinError as exc:
                        status = self.store.failed(row, exc)
                        self.event("delivery_failed", status="failed", error_code=exc.code,
                                   delivery_status=status, attempt=row["attempts"] + 1, **exc.details)
                        if exc.code == "WEIXIN_SESSION_EXPIRED":
                            raise
            for delivered in self.store.delivered_responses():
                session = IntentSession.model_validate_json(delivered["session"])
                warnings = self.agent.record_response(session, delivered["response"],
                                                       trace_id=delivered["trace_id"])
                if warnings:
                    with self.observer.span("weixin.delivery", trace_id=delivered["trace_id"]):
                        self.event("memory_warning", status="failed", warnings=list(warnings))
                self.store.recorded(delivered)
            await asyncio.sleep(0.1)
