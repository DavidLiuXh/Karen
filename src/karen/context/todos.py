"""Source-backed follow-ups stored alongside memory extraction jobs."""

import re
from datetime import date, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from pydantic import Field

from .contracts import Contract, Extraction
from .storage import stable_id

TODO_CAPTURE = "proactive_todo_capture"
TODO_USER_INPUT = "cli_proactive_todo_input"

RELATIVE_DAYS = {
    "今天": 0, "明天": 1, "明日": 1, "后天": 2, "大后天": 3,
    "today": 0, "tomorrow": 1, "the day after tomorrow": 2,
}
RELATIVE_DAY_PATTERN = re.compile(
    r"大后天|后天|明天|明日|今天|\b(?:the day after tomorrow|tomorrow|today)\b",
    re.IGNORECASE,
)


class TodoChange(Contract):
    action: Literal["add", "done", "cancel", "reschedule"]
    quote: str = Field(min_length=1, max_length=1000)
    title: str = Field(min_length=1, max_length=160)
    due: date | None = None
    due_phrase: str | None = Field(default=None, min_length=1, max_length=80)


class TodoExtraction(Extraction):
    todos: list[TodoChange] = Field(default_factory=list, max_length=8)


class TodoEventExtraction(TodoExtraction):
    event_id: str


class TodoBatchExtraction(Contract):
    events: list[TodoEventExtraction]


def captures_todos(event):
    return event.event_type == "user_message" and event.payload.get(TODO_CAPTURE) is True


def resolve_due(event, change):
    # The model identifies dates from language. Resolve common relative days against
    # the user's actual calendar day, even if the provider returned an off-by-one date.
    phrase = change.due_phrase
    if change.due is None and phrase is None:
        return None
    if phrase is not None and phrase not in change.quote:
        return None
    relative_days = {match.casefold() for match in RELATIVE_DAY_PATTERN.findall(phrase or change.quote)}
    if len(relative_days) > 1:
        return None
    if relative_days:
        local_day = event.occurred_at.astimezone(ZoneInfo(event.timezone)).date()
        return local_day + timedelta(days=RELATIVE_DAYS[relative_days.pop()])
    return change.due if phrase else None


def preserve_relative_summary_dates(text, source_text, changes):
    phrases = {
        change.due_phrase for change in changes
        if change.due_phrase and change.due_phrase in change.quote
    }
    for phrase in phrases:
        if RELATIVE_DAY_PATTERN.fullmatch(phrase):
            text = re.sub(
                rf"({re.escape(phrase)})\s*[(（][^()（）\n]*?\b(\d{{4}}-\d{{2}}-\d{{2}})\b"
                r"[^()（）\n]*[)）]",
                lambda match: match[0] if match[2] in source_text else match[1],
                text,
            )
    return text


def quote_offset(event, change):
    text = event.payload.get("content")
    if not captures_todos(event) or not isinstance(text, str) or not change.title.strip():
        return None
    offset = text.find(change.quote)
    if offset < 0 or text.find(change.quote, offset + 1) >= 0:
        return None
    return offset


class TodoStore:
    def __init__(self, storage):
        self.storage = storage

    @staticmethod
    def apply(conn, event, changes, now):
        closed_reminder = conn.execute(
            "SELECT 1 FROM todo_closed_reminders WHERE request_id=?", (event.request_id,),
        ).fetchone()
        for change in changes:
            if closed_reminder and change.action == "add":
                continue
            offset = quote_offset(event, change)
            if offset is None:
                continue
            title = change.title.strip()
            day = resolve_due(event, change)
            due = day.isoformat() if day else None
            change_id = stable_id(event.event_id, "todo", str(offset))
            inserted = conn.execute(
                "INSERT OR IGNORE INTO todo_evidence VALUES(?,?,?,?,?)",
                (change_id, event.event_id, offset, change.quote, event.occurred_at.timestamp()),
            )
            if not inserted.rowcount:
                continue
            if change.action == "add":
                conn.execute(
                    "INSERT INTO todos(id,title,due,created,original,current) VALUES(?,?,?,?,?,?)",
                    (change_id[:12], title, due, now.timestamp(), change_id, change_id),
                )
                continue
            matches = conn.execute(
                "SELECT t.id,e.occurred FROM todos t JOIN todo_evidence e ON e.id=t.current "
                "WHERE t.state='open' AND t.title=? COLLATE NOCASE", (title,),
            ).fetchall()
            if len(matches) != 1 or matches[0]["occurred"] > event.occurred_at.timestamp():
                continue
            if change.action == "reschedule":
                conn.execute("UPDATE todos SET due=?,current=? WHERE id=?", (due, change_id, matches[0]["id"]))
            else:
                conn.execute(
                    "UPDATE todos SET state=?,current=? WHERE id=?",
                    (change.action, change_id, matches[0]["id"]),
                )

    @staticmethod
    def _open(conn):
        return conn.execute("""
            SELECT t.*, o.event_id AS event_id, o.quote AS quote,
                   e.event_id AS current_event_id, e.quote AS current_quote
            FROM todos t JOIN todo_evidence o ON o.id=t.original
            JOIN todo_evidence e ON e.id=t.current
            WHERE t.state='open' ORDER BY t.due IS NULL,t.due,t.created,t.id
        """).fetchall()

    def open(self):
        with self.storage.connection() as conn:
            return self._open(conn)

    def titles(self):
        with self.storage.connection() as conn:
            return [row[0] for row in conn.execute(
                "SELECT title FROM todos WHERE state='open' ORDER BY created DESC LIMIT 40"
            )]

    def dismiss_reminder(self, request_id):
        with self.storage.connection() as conn:
            conn.execute("INSERT OR IGNORE INTO todo_closed_reminders VALUES(?)", (request_id,))
            conn.execute("""
                UPDATE todos SET state='dismiss' WHERE state='open' AND original IN (
                    SELECT t.id FROM todo_evidence t JOIN events e USING(event_id)
                    WHERE e.request_id=? AND e.event_type='user_message'
                )
            """, (request_id,))

    def update(self, todo_id, state):
        with self.storage.connection() as conn:
            return bool(conn.execute(
                "UPDATE todos SET state=? WHERE id=? AND state='open'", (state, todo_id),
            ).rowcount)

    def reserve_task(self, todo_id, new_id):
        with self.storage.connection() as conn:
            conn.execute(
                "UPDATE todos SET task_id=? WHERE id=? AND state='open' AND task_id IS NULL",
                (new_id, todo_id),
            )
            return conn.execute("""
                SELECT t.*, o.event_id, o.quote, e.event_id AS current_event_id,
                       e.quote AS current_quote
                FROM todos t JOIN todo_evidence o ON o.id=t.original
                JOIN todo_evidence e ON e.id=t.current
                WHERE t.id=? AND t.task_id IS NOT NULL
            """, (todo_id,)).fetchone()

    def daily(self, now):
        if now.hour < 9:
            return []
        today = now.date()
        with self.storage.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            last = conn.execute("SELECT day,checked FROM todo_daily WHERE id=1").fetchone()
            if last and last["day"] >= today.isoformat():
                return []
            horizon = (today + timedelta(days=7)).isoformat()
            rows = [
                row for row in self._open(conn)
                if (row["due"] is not None and row["due"] <= horizon)
                or (row["due"] is None and (last is None or row["created"] > last["checked"]))
            ][:5]
            conn.execute(
                "INSERT INTO todo_daily VALUES(1,?,?) "
                "ON CONFLICT(id) DO UPDATE SET day=excluded.day,checked=excluded.checked",
                (today.isoformat(), now.timestamp()),
            )
            return rows
