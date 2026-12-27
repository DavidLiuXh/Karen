"""Independent task sessions, bounded admission, cancellation and turn events."""

import asyncio
import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from dynamic_graph import CancellationToken
from dynamic_graph.execution.errors import RunFailure

from ..context.todos import TODO_USER_INPUT
from ..intent import IntentSession
from ..intent.recognizer import Message
from ..message import messages
from ..model.response import format_task_event
from ..observability import Observer
from .macos_awake import keep_macos_awake
from .storage import TaskStorageError

DEFAULT_MAX_CONCURRENT_TASKS = 2


@dataclass(frozen=True)
class TaskRound:
    turn_id: str
    text: str
    received_at: datetime
    event: "TaskEvent"


@dataclass
class ManagedTask:
    task_id: str
    session: IntentSession | None
    title: str = ""
    current_input: str = ""
    closed: bool = False
    turns: list[TaskRound] = field(default_factory=list)
    state: str = "queued"
    turn: Any = None
    error: str | None = None
    turn_count: int = 0
    restored_execution: bool = False
    save_failed: bool = False
    runner: asyncio.Task | None = field(default=None, repr=False)
    token: CancellationToken = field(default_factory=CancellationToken, repr=False)


@dataclass(frozen=True)
class TaskEvent:
    task_id: str
    state: str
    turn: Any = None
    error: str | None = None
    source: Any = None
    turn_id: str | None = None
    deliverables: tuple = ()
    blocked_node: str | None = None
    approval: dict | None = None


class TaskManager:
    def __init__(
        self, agent, *, max_concurrent=DEFAULT_MAX_CONCURRENT_TASKS, observer=None, store=None,
        keep_awake=False,
    ):
        if type(max_concurrent) is not int or max_concurrent < 1:
            raise ValueError("max_concurrent must be a positive integer")
        self.agent = agent
        self.observer = observer or Observer()
        self.tasks: dict[str, ManagedTask] = {}
        self.events = asyncio.Queue()
        self._weixin_events = None
        self._weixin_agent = None
        self._weixin_owner_key = None
        self._weixin_source_lookup = None
        self._slots = asyncio.Semaphore(max_concurrent)
        self._closed = False
        self._keep_awake = keep_awake
        self.store = store
        if store is not None:
            for row in store.summaries():
                self.tasks[row["task_id"]] = ManagedTask(
                    row["task_id"], None, title=row["title"], closed=bool(row["closed"]),
                    state=row["state"], error=row["error"], turn_count=row["turn_no"],
                    restored_execution=row["state"] == "completed" and bool(row["run_id"]),
                )

    def attach_weixin(self, agent, account_id, owner_id, *, source_lookup=None):
        """Share the task ledger only with one bound personal Weixin account."""
        if self.store is None or self._weixin_events is not None:
            raise ValueError("TASK_WEIXIN_ATTACH_INVALID")
        owner_key = hashlib.sha256(json.dumps([account_id, owner_id]).encode()).hexdigest()
        self.store.bind_weixin(owner_key)
        self._weixin_owner_key = owner_key
        self._weixin_agent = agent
        self._weixin_source_lookup = source_lookup
        self._weixin_events = asyncio.Queue()
        return self._weixin_events

    def _weixin_source_key(self, source):
        if self._weixin_owner_key is None or not isinstance(source, sqlite3.Row):
            return None
        return hashlib.sha256(
            json.dumps([self._weixin_owner_key, source["message_id"]]).encode(),
        ).hexdigest()

    def settled_weixin_input(self, source):
        return self.store.settled_input(self._weixin_source_key(source))

    def resumable_weixin_input(self, source):
        source_key = self._weixin_source_key(source)
        if source_key is None:
            return False
        return any(
            not task.closed and task.state in {"interrupted", "queued", "running"}
            and (row := self.store.latest_turn(task.task_id)) is not None
            and row["input_source"] == source_key
            and row["source_row_id"] == source["id"]
            and (not row["was_running"] or row["run_id"])
            for task in self.tasks.values()
        )

    def historical_candidates(self, session, source, after, *, evidence_terms=None):
        if self.store is None or self._closed:
            return ()
        project = session.user_context.get("project_id")
        if project is not None and (not isinstance(project, str) or not project):
            return ()
        channel = session.user_context.get("reply_channel")
        if channel == "weixin" and self._weixin_source_key(source) is not None:
            prefix = f"weixin:{self._weixin_owner_key}:"
            return self.store.recent_history_candidates(
                project=project, channel="weixin", owner_prefix=prefix, after=after,
                evidence_terms=evidence_terms,
            )
        # The Todo marker requests capture for a human typing at the same CLI.
        # It is a feature annotation, not a different transport. Unknown
        # sources still fail closed, and storage checks the bound owner.
        if channel is None and (source is None or source == TODO_USER_INPUT):
            return self.store.recent_history_candidates(
                project=project, channel="cli", after=after, evidence_terms=evidence_terms,
            )
        return ()

    def session_for(self, task):
        if task.session is None:
            try:
                task.session = self.store.session(task.task_id)
            except (OSError, sqlite3.Error, ValueError) as exc:
                raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc
        return task.session

    def history(self, task_id):
        task = self.tasks[task_id]
        heading = messages.TASK_LIST_ITEM.format(
            task_id=task_id, title=task.title,
            state=messages.TASK_CLOSED_LABEL if task.closed else messages.TASK_STATE_LABELS[task.state],
        )
        parts = [heading]
        for row in self.store.history(task_id):
            entries = json.loads(row["deliverables_json"])
            answer = "\n".join(entry["text"] for entry in entries if entry["kind"] == "text")
            if row["state"] == "interrupted" and not answer:
                answer = messages.TASK_INTERRUPTED if row["was_running"] else messages.TASK_INTERRUPTED_QUEUED
            elif row["state"] == "cancelled" and not answer:
                answer = messages.TASK_CANCELLED
            files = self.delivery_lines(entries)
            parts.append(messages.TASK_HISTORY_ROUND.format(
                number=row["turn_no"], state=messages.TASK_STATE_LABELS[row["state"]],
                text=row["text"], answer="\n".join(filter(None, (answer, *files))),
            ).rstrip())
        if task.save_failed:
            parts.append(messages.TASK_RESULT_NOT_SAVED)
        return "\n\n".join(parts)

    def delivery_items(self, entries):
        items = []
        for entry in entries:
            item = dict(entry)
            if item["kind"] == "file":
                if item.get("storage") == "path_only":
                    path = Path(item["source_path"])
                    try:
                        item["available"] = path.is_file() and path.resolve() == path
                    except (OSError, RuntimeError, ValueError):
                        item["available"] = False
                    item["path"] = str(path)
                else:
                    path = self.store.files / item["relative_path"] if item["available"] else None
                    item["available"] = bool(path and path.is_file() and not path.is_symlink())
                    item["path"] = str(path) if item["available"] else None
            items.append(item)
        return items

    def delivery_lines(self, entries):
        lines = []
        for item in self.delivery_items(entries):
            if item["kind"] == "file":
                if item["available"]:
                    lines.append(messages.TASK_DELIVERY_FILE.format(name=item["name"], path=item["path"]))
                elif item.get("storage") == "path_only":
                    lines.append(messages.TASK_LOCAL_FILE_MISSING.format(path=item["path"]))
                else:
                    lines.append(messages.TASK_DELIVERY_MISSING.format(name=item["name"]))
            elif item["kind"] == "file_limit":
                lines.append(messages.TASK_DELIVERY_LIMIT)
        return lines

    def restore_waiting(self, session):
        """Retain the existing Weixin single-session clarification checkpoint."""
        if not session.questions:
            raise ValueError("NO_PENDING_QUESTIONS")
        task_id = uuid4().hex[:8]
        task = ManagedTask(task_id, session.model_copy(deep=True), state="waiting")
        self.tasks[task_id] = task
        self._observe(task)
        return task

    def latest_interruption(self, task_id):
        if self.store is None or self.tasks[task_id].state != "interrupted":
            return None
        try:
            return self.store.latest_turn(task_id)
        except (OSError, sqlite3.Error) as exc:
            raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc

    def restore_interrupted(self, *, weixin=False):
        restored = 0
        for task in tuple(self.tasks.values()):
            if task.closed or task.state != "interrupted":
                continue
            row = self.latest_interruption(task.task_id)
            if row is None or (row["was_running"] and not row["run_id"]):
                continue
            if bool(row["input_source"]) != weixin:
                continue
            source = None
            if weixin:
                if self._weixin_source_lookup is None or row["source_row_id"] is None:
                    continue
                source = self._weixin_source_lookup(row["source_row_id"])
                if row["input_source"] != self._weixin_source_key(source):
                    continue
            self.submit(
                row["text"], self.session_for(task), task_id=task.task_id,
                received_at=datetime.fromisoformat(row["received_at"]),
                requeue_turn_id=row["turn_id"], resume_run_id=row["run_id"], source=source,
            )
            restored += 1
        return restored

    def decide_approval(self, approval_id, *, approved, source=None):
        if self.store is None or self._closed:
            return False
        if source == TODO_USER_INPUT:
            source = None
        if source is not None and self._weixin_source_key(source) is None:
            return False
        for task in self.tasks.values():
            if task.closed or task.state != "waiting_approval" or task.save_failed:
                continue
            row = self.store.latest_turn(task.task_id)
            if (row is None or not row["approval_json"]
                    or json.loads(row["approval_json"])["approval_id"] != approval_id):
                continue
            if approved:
                # Approval may only resume its persisted graph, never readmit
                # the text as a fresh task if the checkpoint link is missing.
                if not row["run_id"]:
                    return False
                self.submit(
                    row["text"], self.session_for(task), task_id=task.task_id,
                    received_at=datetime.fromisoformat(row["received_at"]), source=source,
                    requeue_turn_id=row["turn_id"], resume_run_id=row["run_id"], approval_id=approval_id,
                )
            elif self.store.reject_approval(row["turn_id"], approval_id, messages.TASK_CANCELLED):
                task.state = "cancelled"
                self.session_for(task)
                self._observe(task)
            else:
                return False
            self.observer.emit("task.approval_decided", data={
                "task_id": task.task_id, "turn_id": row["turn_id"], "approval_id": approval_id,
                "approved": approved, "channel": "weixin" if source is not None else "cli",
            })
            return True
        return False

    def submit(self, text, session, *, task_id=None, received_at=None, source=None, routing=None,
               requeue_turn_id=None, resume_run_id=None, bound_workflow_id=None, new_task_id=None,
               allow_reminder=False, approval_id=None, seed_conversation=False):
        if self._closed:
            raise ValueError("TASK_MANAGER_CLOSED")
        if not text.strip():
            raise ValueError("EMPTY_TASK_INPUT")
        if requeue_turn_id is None and sum(t.state == "queued" for t in self.tasks.values()) >= 32:
            raise ValueError("TASK_QUEUE_FULL")
        if task_id is not None and new_task_id is not None:
            raise ValueError("CONFLICTING_TASK_IDS")
        if task_id is None:
            if new_task_id is not None and new_task_id in self.tasks:
                raise ValueError("TASK_ID_ALREADY_EXISTS")
            task_id = new_task_id or uuid4().hex[:8]
            while task_id in self.tasks:
                task_id = uuid4().hex[:8]
            task = ManagedTask(
                task_id,
                (session.next_turn() if seed_conversation else session.new_request()).model_copy(
                    update={"bound_workflow_id": bound_workflow_id},
                ),
                title=text.splitlines()[0][:80],
            )
        else:
            task = self.tasks[task_id]
            if task.save_failed:
                raise TaskStorageError("TASK_STORAGE_UNAVAILABLE")
            if (task.closed or task.state in {"queued", "running"}
                    or (task.state == "waiting_approval" and approval_id is None)
                    or (task.runner is not None and not task.runner.done())):
                raise ValueError("TASK_NOT_WAITING")
        channel_context = session.user_context
        session = self.session_for(task)
        source_key = self._weixin_source_key(source)
        source_row_id = source["id"] if source_key is not None else None
        agent = self._weixin_agent if source_key is not None else self.agent
        if self._weixin_agent is not None:
            # Retain task identity and history, but not the old channel's delivery instructions.
            flags = ("reply_channel", "file_delivery", "cli_file_deliveries")
            user_context = {k: v for k, v in session.user_context.items() if k not in flags}
            user_context.update({k: channel_context[k] for k in flags if k in channel_context})
            session = session.model_copy(update={"user_context": user_context})
        if session.bound_workflow_id is not None and task_id in self.tasks and requeue_turn_id is None:
            session = session.model_copy(update={"bound_workflow_id": None})
        turn_id = requeue_turn_id or uuid4().hex
        received_at = received_at or datetime.now(UTC)
        if self.store is not None:
            try:
                if resume_run_id is not None:
                    session = self.store.execution_session(turn_id)
                    if self._weixin_agent is not None:
                        row = self.store.latest_turn(task_id)
                        if approval_id is not None or row["approved_id"] is not None:
                            agent = (self._weixin_agent if session.user_context.get("reply_channel") == "weixin"
                                     else self.agent)
                        elif session.user_context.get("reply_channel") != channel_context.get("reply_channel"):
                            raise ValueError("TASK_RESUME_CHANNEL_MISMATCH")
                elif task.state == "interrupted":
                    interrupted = []
                    for row in self.store.interrupted_suffix(task_id):
                        if row["turn_id"] == requeue_turn_id:
                            continue
                        interrupted.extend((
                            Message(role="user", content=row["text"]),
                            Message(role="assistant", content=(
                                messages.TASK_INTERRUPTED if row["was_running"]
                                else messages.TASK_INTERRUPTED_QUEUED
                            )),
                        ))
                    session = session.model_copy(update={"messages": (*session.messages, *interrupted)})
                    # A route computed before restoring the interrupted inputs used less evidence.
                    routing = None
                if requeue_turn_id is None:
                    self.store.enqueue(
                        task_id, task.title, session, turn_id, text, received_at, task.turn_count + 1,
                        **({"source_key": source_key, "source_row_id": source_row_id}
                           if source_key is not None else {}),
                    )
                    task.turn_count += 1
                else:
                    self.store.requeue(
                        task_id, requeue_turn_id, run_id=resume_run_id, source_key=source_key,
                        source_row_id=source_row_id, approval_id=approval_id,
                    )
            except (OSError, sqlite3.Error) as exc:
                raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc
        self.tasks[task_id] = task
        task.state = "queued"
        task.token = CancellationToken()
        task.turn, task.error = None, None
        task.restored_execution = False
        task.current_input = text
        task.runner = asyncio.create_task(
            self._run(
                task, session, turn_id, text, received_at, source, routing, resume_run_id, agent,
                capture_todo=source == TODO_USER_INPUT and requeue_turn_id is None,
                allow_reminder=allow_reminder,
            )
        )

        def cancelled_before_start(future):
            if future.cancelled():
                if task.state != "interrupted":
                    task.state = "cancelled"
                event = TaskEvent(task.task_id, task.state, source=source, turn_id=turn_id)
                self._record_round(task, text, received_at, event, session)

        task.runner.add_done_callback(cancelled_before_start)
        self._observe(task)
        return task

    def _observe(self, task):
        self.observer.emit(
            "task.state",
            data={
                "task_id": task.task_id,
                "state": task.state,
                "request_id": task.session.request_id,
                "error_code": task.error,
                "closed": task.closed,
                "turn_count": task.turn_count,
            },
        )

    async def _run(
        self, task, session, turn_id, text, received_at, source, routing, resume_run_id, agent,
        *, capture_todo=False, allow_reminder=False,
    ):
        blocked_node = None
        approval = None
        try:
            async with self._slots:
                if self.store is not None:
                    try:
                        self.store.start(turn_id)
                    except (OSError, sqlite3.Error) as exc:
                        raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc
                task.state = "running"
                self._observe(task)
                with (
                    self.observer.span("task.turn", task_id=task.task_id, turn_id=turn_id),
                    keep_macos_awake(self._keep_awake, self.observer),
                ):
                    if resume_run_id is not None:
                        turn = await agent.resume_execution(
                            session, run_id=resume_run_id, task_id=task.task_id, turn_id=turn_id,
                            cancellation_token=task.token,
                        )
                    else:
                        turn = await agent.advance(
                            session, text, received_at=received_at, cancellation_token=task.token,
                            continue_task=bool(session.messages or session.questions),
                            task_id=task.task_id, turn_id=turn_id,
                            **({"routing": routing} if routing is not None else {}),
                            **({"capture_todo": True} if capture_todo else {}),
                            **({"allow_reminder": True} if allow_reminder else {}),
                        )
                task.turn = turn
                if task.token.cancelled:
                    if task.state != "interrupted":
                        task.state = "cancelled"
                elif turn.result is not None:
                    task.state = (
                        "waiting_approval"
                        if turn.result.execution_status == "AWAITING_APPROVAL"
                        else "completed"
                        if turn.result.execution_status == "COMPLETED"
                        and turn.result.output_complete
                        else "cancelled"
                        if turn.result.execution_status == "CANCELLED"
                        else "failed"
                    )
                    if task.state == "waiting_approval":
                        approval = turn.result.approval_requests[0]
                else:
                    task.state = "completed" if turn.response is not None else "waiting"
        except asyncio.CancelledError:
            if task.state != "interrupted":
                task.state = "cancelled"
        except RunFailure as exc:
            task.state = "interrupted" if resume_run_id is not None else "failed"
            task.error = exc.code
            blocked_node = exc.node_id
        except Exception as exc:
            task.state = "failed"
            task.error = str(exc) if isinstance(exc, TaskStorageError) else getattr(exc, "code", type(exc).__name__)
        finally:
            event = TaskEvent(task.task_id, task.state, task.turn, task.error, source, turn_id,
                              blocked_node=blocked_node, approval=approval)
            self._record_round(task, text, received_at, event, session)

    def _record_round(self, task, text, received_at, event, starting_session):
        answer = format_task_event(event)
        session = task.session
        turn = event.turn
        result = turn.result if turn is not None else None
        files = getattr(turn, "deliverables", ()) if turn is not None else ()
        if event.state == "waiting_approval":
            session = turn.session
        elif event.state != "interrupted":
            session = turn.session if turn is not None else starting_session
            history_answer = answer
            if result is not None and result.artifacts:
                history_answer += "\n" + json.dumps({"artifacts": result.artifacts}, ensure_ascii=False)
            if files:
                history_answer += "\n" + "\n".join(self.delivery_lines(files))
            history = session.messages
            if turn is None:
                history = (*history, Message(role="user", content=text))
                session = session.model_copy(update={"reply": answer})
            if not history or history[-1].role != "assistant" or history[-1].content != history_answer:
                session = session.model_copy(update={
                    "messages": (*history, Message(role="assistant", content=history_answer)),
                })
        if self.store is not None:
            entries = files
            if event.state != "interrupted" or event.error:
                entries = ({"kind": "text", "text": answer}, *files)
            try:
                self.store.settle(
                    task.task_id, event.turn_id, session, event.state,
                    trace_id=turn.trace_id if turn is not None else None,
                    run_id=result.run_id if result is not None else None, error=event.error,
                    deliverables=entries,
                    **({"approval": event.approval} if event.approval is not None else {}),
                )
            except (OSError, sqlite3.Error):
                task.save_failed = True
                task.state = "failed"
                task.error = "TASK_RESULT_NOT_SAVED"
                event = replace(event, state=task.state, error=task.error)
            else:
                event = replace(event, deliverables=entries)
        task.session = session
        if self.store is None:
            task.turn_count += 1
        round_record = TaskRound(event.turn_id, text, received_at, event)
        if task.turns and task.turns[-1].turn_id == event.turn_id:
            task.turns[-1] = round_record
        else:
            task.turns.append(round_record)
        self._observe(task)
        target = self._weixin_events if self._weixin_source_key(event.source) is not None else self.events
        target.put_nowait(event)

    def cancel(self, task_id, *, finish_memory=True):
        task = self.tasks[task_id]
        if task.closed or task.state in {"completed", "failed", "cancelled", "interrupted"}:
            return
        self.session_for(task)
        if task.state == "waiting_approval":
            row = self.store.latest_turn(task_id)
            self.decide_approval(json.loads(row["approval_json"])["approval_id"], approved=False)
            return
        release_memory = finish_memory and (
            task.state == "waiting" or (task.state == "queued" and task.session.questions)
        )
        if task.state == "waiting":
            session = task.session.model_copy(
                update={
                    "clarification_items": (),
                    "workflow_pending": None,
                    "reply": messages.TASK_CANCELLED,
                    "displayed_question_ids": (),
                }
            )
            if self.store is not None:
                try:
                    self.store.cancel_waiting(task_id, session)
                except (OSError, sqlite3.Error) as exc:
                    raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc
            task.session = session
        if release_memory:
            self._finish_memory_request(task)
        task.token.cancel()
        task.state = "cancelled"
        if task.runner is not None and not task.runner.done():
            task.runner.cancel()
        else:
            self._observe(task)

    def finish(self, task_id):
        task = self.tasks[task_id]
        if task.save_failed:
            raise TaskStorageError("TASK_STORAGE_UNAVAILABLE")
        if task.state in {"queued", "running", "waiting_approval"} or (task.runner and not task.runner.done()):
            raise ValueError("TASK_NOT_WAITING")
        self.session_for(task)
        if self.store is not None:
            try:
                self.store.finish(task_id)
            except (OSError, sqlite3.Error) as exc:
                raise TaskStorageError("TASK_STORAGE_UNAVAILABLE") from exc
        if task.state == "waiting":
            self._finish_memory_request(task)
        task.closed = True
        self._observe(task)

    def _finish_memory_request(self, task):
        finish = getattr(self.agent, "finish_memory_request", None)
        if finish is not None:
            finish(task.session)

    async def drain(self):
        await asyncio.gather(
            *(t.runner for t in self.tasks.values() if t.runner), return_exceptions=True
        )

    async def close(self):
        self._closed = True
        for task in self.tasks.values():
            if self.store is None:
                self.cancel(task.task_id, finish_memory=False)
            elif task.state in {"queued", "running"} and task.runner is not None:
                task.state = "interrupted"
                task.token.cancel()
                task.runner.cancel()
        await self.drain()
