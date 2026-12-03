"""CLI follow-up review and daily notices."""

import asyncio
import json
import sqlite3
from datetime import datetime
from uuid import uuid4
from zoneinfo import ZoneInfo

from ..context.todos import TodoStore
from ..message import messages
from .storage import TaskStorageError


class TodoConsole:
    def __init__(self, storage, manager, session, *, clock=None):
        self.store = TodoStore(storage)
        self.manager = manager
        self.session = session
        self.zone = ZoneInfo(session.timezone)
        self.clock = clock or (lambda: datetime.now(self.zone))

    def now(self):
        return self.clock().astimezone(self.zone)

    def render(self, rows, today):
        lines = []
        for row in rows:
            due = row["due"]
            reason = (
                messages.TODO_UNDATED if due is None else
                messages.TODO_OVERDUE.format(due=due) if due < today else
                messages.TODO_DUE.format(due=due)
            )
            quote = row["quote"]
            if row["event_id"] != row["current_event_id"] or quote != row["current_quote"]:
                quote += messages.TODO_CHANGED.format(quote=row["current_quote"])
            task_id = row["task_id"]
            next_step = (
                messages.TODO_TASK_LINK.format(task_id=task_id)
                if task_id in self.manager.tasks else
                messages.TODO_NEXT_STEP.format(todo_id=row["id"])
            )
            lines.append(messages.TODO_ITEM.format(
                todo_id=row["id"], title=row["title"], reason=reason, quote=quote,
                next_step=next_step,
            ))
        return "\n\n".join(lines)

    async def tick(self, notice):
        now = self.now()
        rows = await asyncio.to_thread(self.store.daily, now)
        if rows:
            notice(messages.TODO_DIGEST.format(items=self.render(rows, now.date().isoformat())))

    async def run(self, notice):
        try:
            while True:
                await self.tick(notice)
                await asyncio.sleep(30)
        except (OSError, sqlite3.Error):
            notice(messages.TODO_UNAVAILABLE)

    async def handle(self, text):
        parts = text.split()
        if not parts or parts[0] != "/todo":
            return None
        try:
            if len(parts) == 1:
                rows = await asyncio.to_thread(self.store.open)
                return self.render(rows, self.now().date().isoformat()) or messages.TODO_EMPTY
            if len(parts) != 3:
                return messages.TODO_USAGE
            _, action, todo_id = parts
            if action in {"done", "dismiss"}:
                changed = await asyncio.to_thread(self.store.update, todo_id, action)
                return messages.TODO_UPDATED if changed else messages.TODO_UNKNOWN
            if action == "accept":
                return await self.accept(todo_id)
            return messages.TODO_USAGE
        except (OSError, sqlite3.Error, TaskStorageError):
            return messages.TODO_UNAVAILABLE

    async def accept(self, todo_id):
        row = await asyncio.to_thread(self.store.reserve_task, todo_id, uuid4().hex[:8])
        if row is None:
            return messages.TODO_UNKNOWN
        task_id = row["task_id"]
        if task_id not in self.manager.tasks:
            if row["state"] != "open":
                return messages.TODO_UNKNOWN
            evidence = [{"event_id": row["event_id"], "quote": row["quote"]}]
            latest = {"event_id": row["current_event_id"], "quote": row["current_quote"]}
            if latest != evidence[0]:
                evidence.append(latest)
            request = messages.TODO_REQUEST.format(
                title=row["title"], due=row["due"] or messages.TODO_UNDATED,
                evidence=json.dumps(evidence, ensure_ascii=False),
            )
            try:
                self.manager.submit(
                    request, self.session, new_task_id=task_id, source="proactive_todo",
                )
            except TaskStorageError:
                raise
            except ValueError as error:
                return messages.TASK_INPUT_REJECTED.format(code=str(error))
        return messages.TODO_ACCEPTED.format(task_id=task_id)
