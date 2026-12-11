"""Transactional inbox, conversation checkpoint and transport-only outbox."""

import hashlib
import json
import os
import sqlite3
import time
from datetime import UTC, datetime
from uuid import uuid4

from ...intent import IntentSession
from ...message import messages
from .api import WeixinError
from .auth import acquire_lock, private_root

PROGRESS_ITEM = json.dumps({"type": 1, "text_item": {"text": messages.WEIXIN_PROGRESS}}, ensure_ascii=False)


def text_items(text):
    """Keep each text request below 4 KB without breaking Unicode characters."""
    part, size = [], 0
    for character in text:
        length = len(character.encode())
        if size + length > 4000:
            yield {"type": 1, "text_item": {"text": "".join(part)}}
            part, size = [], 0
        part.append(character)
        size += length
    if part:
        yield {"type": 1, "text_item": {"text": "".join(part)}}


class WeixinStore:
    def __init__(self, root, credentials):
        root = private_root(root)
        self._lock = None
        self.db = None
        try:
            self._lock = acquire_lock(root)
            self.root = private_root(root / hashlib.sha256(credentials.account_id.encode()).hexdigest())
            path = self.root / "state.sqlite3"
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            os.fchmod(fd, 0o600)
            os.close(fd)
            self.db = sqlite3.connect(path)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS inbox (
                    id INTEGER PRIMARY KEY, message_id TEXT NOT NULL UNIQUE,
                    message TEXT NOT NULL, received_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    response TEXT, session TEXT, trace_id TEXT,
                    record_response INTEGER NOT NULL DEFAULT 0,
                    response_recorded INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS inbox_status ON inbox(status, id);
                CREATE TABLE IF NOT EXISTS outbox (
                    id INTEGER PRIMARY KEY, inbox_id INTEGER NOT NULL,
                    client_id TEXT NOT NULL UNIQUE, item TEXT, file_path TEXT, file_name TEXT,
                    status TEXT NOT NULL DEFAULT 'pending', attempts INTEGER NOT NULL DEFAULT 0,
                    next_attempt REAL NOT NULL DEFAULT 0, error_code TEXT,
                    is_progress INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS outbox_status ON outbox(status, id);
                CREATE TABLE IF NOT EXISTS files (
                    id TEXT PRIMARY KEY, run_id TEXT NOT NULL, path TEXT NOT NULL, name TEXT NOT NULL
                );
            """)
            self._set("owner", credentials.owner_id, initialize=True)
            if self._get("owner") != credentials.owner_id:
                raise WeixinError("WEIXIN_OWNER_CHANGED")
            with self.db:
                columns = {row["name"] for row in self.db.execute("PRAGMA table_info(outbox)")}
                if "is_progress" not in columns:
                    self.db.execute("BEGIN")
                    self.db.execute("ALTER TABLE outbox ADD COLUMN is_progress INTEGER NOT NULL DEFAULT 0")
                    # Identify the exact notification written by the original on-disk format.
                    self.db.execute("UPDATE outbox SET is_progress=1 WHERE item=? AND file_path IS NULL",
                                    (PROGRESS_ITEM,))
                self.db.execute("""
                    UPDATE outbox SET status='superseded' WHERE is_progress=1
                    AND status IN ('pending', 'failed')
                    AND inbox_id IN (SELECT id FROM inbox WHERE status='done')
                """)
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        if self._lock is not None:
            self._lock.close()
            self._lock = None

    def _get(self, key):
        row = self.db.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set(self, key, value, *, initialize=False):
        command = "INSERT OR IGNORE" if initialize else "INSERT OR REPLACE"
        self.db.execute(f"{command} INTO state(key, value) VALUES (?, ?)", (key, value))
        if initialize:
            self.db.commit()

    @property
    def cursor(self):
        return self._get("cursor") or ""

    def session(self, initial):
        value = self._get("session")
        return IntentSession.model_validate_json(value) if value else initial

    def accept(self, batch, owner):
        messages = batch.get("msgs", [])
        cursor = batch.get("get_updates_buf")
        if not isinstance(messages, list) or len(messages) > 200:
            raise WeixinError("WEIXIN_BATCH_INVALID")
        if cursor is not None and not isinstance(cursor, str):
            raise WeixinError("WEIXIN_CURSOR_INVALID")
        accepted, ignored = 0, 0
        with self.db:
            if self.db.execute("SELECT count(*) FROM inbox WHERE status='pending'").fetchone()[0] > 1000:
                raise WeixinError("WEIXIN_INBOX_FULL", retryable=True)
            for message in messages:
                if not isinstance(message, dict) or (
                    message.get("from_user_id") != owner or message.get("group_id")
                    or message.get("message_type") != 1 or message.get("message_state") != 2
                    or not message.get("context_token")
                    or not isinstance(message.get("context_token"), str)
                    or not isinstance(message.get("message_id"), (int, str))
                    or isinstance(message.get("message_id"), bool)
                    or not str(message.get("message_id", ""))
                    or not isinstance(message.get("item_list"), list)
                    or not message["item_list"] or len(message["item_list"]) > 20
                ):
                    ignored += 1
                    continue
                received_at = datetime.now(UTC)
                milliseconds = message.get("create_time_ms")
                if type(milliseconds) is int and 0 < milliseconds < 253402300799000:
                    received_at = datetime.fromtimestamp(milliseconds / 1000, UTC)
                result = self.db.execute(
                    "INSERT OR IGNORE INTO inbox(message_id, message, received_at) VALUES (?, ?, ?)",
                    (str(message["message_id"]), json.dumps(message, ensure_ascii=False),
                     received_at.isoformat()),
                )
                accepted += result.rowcount
            if cursor:
                self._set("cursor", cursor)
        return accepted, ignored

    def next_input(self):
        with self.db:
            row = self.db.execute("SELECT * FROM inbox WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
            if row:
                self.db.execute("UPDATE inbox SET status='running' WHERE id=?", (row["id"],))
        return row

    def _recent_context_message(self):
        return self.db.execute(
            "SELECT message FROM inbox WHERE message_id NOT LIKE 'schedule:%' "
            "AND message_id NOT LIKE 'direct:%' ORDER BY id DESC LIMIT 1"
        ).fetchone()

    def has_reminder_context(self):
        return self._recent_context_message() is not None

    def scheduled_input(self, schedule_id, name, *, text=None):
        """Give each scheduled delivery its own durable inbox/outbox owner."""
        row = self._queue_synthetic_input(
            "schedule:" + uuid4().hex, {"schedule_id": schedule_id, "schedule_name": name}, text,
        )
        if row is None:
            raise ValueError("SCHEDULE_WEIXIN_CONTEXT_MISSING")
        return row

    def queue_direct_message(self, turn_id, text):
        return self._queue_synthetic_input(f"direct:{turn_id}", {}, text) is not None

    def _queue_synthetic_input(self, message_id, metadata, text):
        existing = self.db.execute("SELECT * FROM inbox WHERE message_id=?", (message_id,)).fetchone()
        if existing is not None:
            return existing
        latest = self._recent_context_message()
        if latest is None:
            return None
        message = json.loads(latest["message"])
        source = {"context_token": message["context_token"], **metadata}
        with self.db:
            result = self.db.execute(
                "INSERT INTO inbox(message_id, message, received_at, status) VALUES (?, ?, ?, ?)",
                (message_id, json.dumps(source, ensure_ascii=False),
                 datetime.now(UTC).isoformat(), "running" if text is None else "done"),
            )
            if text is not None:
                self._enqueue_text(result.lastrowid, text)
        return self.db.execute("SELECT * FROM inbox WHERE id=?", (result.lastrowid,)).fetchone()

    def input_by_id(self, row_id):
        return self.db.execute("SELECT * FROM inbox WHERE id=?", (row_id,)).fetchone()

    def recover(self, initial, *, settled=None):
        # Execution cannot be made exactly-once across process death. Fail closed instead of replay.
        rows = self.db.execute("SELECT * FROM inbox WHERE status='running' ORDER BY id").fetchall()
        for row in rows:
            if settled is not None and settled(row):
                continue
            self.finish(row, self.session(initial),
                        messages.WEIXIN_INTERRUPTED, record=False)
        return len(rows)

    def prepare_file(self, run_id, artifact_id, path, name):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO files VALUES (?, ?, ?, ?)",
                            (artifact_id, run_id, path, name))

    def files_for(self, run_id):
        return self.db.execute("SELECT * FROM files WHERE run_id=? ORDER BY id", (run_id,)).fetchall()

    def finish(self, row, session, text, *, files=(), trace_id=None, record=True, save_session=True):
        serialized = session.model_dump_json()
        with self.db:
            if save_session:
                self._set("session", serialized)
            self.db.execute(
                "UPDATE inbox SET status='done', response=?, session=?, trace_id=?, record_response=? WHERE id=?",
                (text, serialized, trace_id, int(record and bool(text)), row["id"]),
            )
            # A completed response replaces an unsent progress notification.
            self.db.execute("""
                UPDATE outbox SET status='superseded' WHERE inbox_id=? AND is_progress=1
                AND status IN ('pending', 'failed')
            """, (row["id"],))
            self._enqueue_text(row["id"], text)
            for file in files:
                self.db.execute(
                    "INSERT INTO outbox(inbox_id, client_id, file_path, file_name) VALUES (?, ?, ?, ?)",
                    (row["id"], uuid4().hex, file["path"], file["name"]),
                )

    def _enqueue_text(self, inbox_id, text):
        for item in text_items(text):
            self.db.execute(
                "INSERT INTO outbox(inbox_id, client_id, item) VALUES (?, ?, ?)",
                (inbox_id, uuid4().hex, json.dumps(item, ensure_ascii=False)),
            )

    def next_output(self):
        # Preserve chunk/file ordering even while the head is backing off.
        row = self.db.execute("""
            SELECT o.*, i.message, i.trace_id FROM outbox o JOIN inbox i ON i.id=o.inbox_id
            WHERE o.status='pending' AND NOT EXISTS (
                SELECT 1 FROM outbox earlier WHERE earlier.inbox_id=o.inbox_id
                AND earlier.id<o.id AND earlier.is_progress=0 AND earlier.status!='sent'
            ) ORDER BY o.id LIMIT 1
        """).fetchone()
        return row if row and row["next_attempt"] <= time.time() else None

    def notice(self, row, text):
        with self.db:
            for item in text_items(text):
                self.db.execute(
                    "INSERT INTO outbox(inbox_id, client_id, item, is_progress) VALUES (?, ?, ?, 1)",
                    (row["id"], uuid4().hex, json.dumps(item, ensure_ascii=False)),
                )

    def progress(self, row):
        self.notice(row, messages.WEIXIN_PROGRESS)

    def uploaded(self, row, item):
        with self.db:
            self.db.execute("UPDATE outbox SET item=? WHERE id=?", (json.dumps(item), row["id"]))

    def sent(self, row):
        with self.db:
            self.db.execute("UPDATE outbox SET status='sent', error_code=NULL WHERE id=?", (row["id"],))

    def failed(self, row, error):
        attempts = row["attempts"] + 1
        status = "pending" if error.retryable and attempts < 5 and not row["is_progress"] else "failed"
        with self.db:
            self.db.execute("""
                UPDATE outbox SET status=?, attempts=?, next_attempt=?, error_code=?
                WHERE id=? AND status='pending'
            """, (status, attempts, time.time() + min(30, 2 ** attempts), error.code, row["id"]))
        # finish() can supersede a notification while its HTTP send is in flight.
        return self.db.execute("SELECT status FROM outbox WHERE id=?", (row["id"],)).fetchone()[0]

    def delivered_responses(self):
        return self.db.execute("""
            SELECT i.* FROM inbox i WHERE i.record_response=1 AND i.response_recorded=0
            AND NOT EXISTS (SELECT 1 FROM outbox o WHERE o.inbox_id=i.id
                            AND o.file_path IS NULL AND o.is_progress=0 AND o.status!='sent')
        """).fetchall()

    def recorded(self, row):
        with self.db:
            self.db.execute("UPDATE inbox SET response_recorded=1 WHERE id=?", (row["id"],))

    def retry_failed(self, context_token):
        with self.db:
            rows = self.db.execute("""
                SELECT DISTINCT i.id, i.message FROM inbox i JOIN outbox o ON o.inbox_id=i.id
                WHERE o.status='failed' AND o.is_progress=0
            """).fetchall()
            for row in rows:
                message = json.loads(row["message"])
                message["context_token"] = context_token
                self.db.execute("UPDATE inbox SET message=? WHERE id=?", (json.dumps(message), row["id"]))
            return self.db.execute("""
                UPDATE outbox SET status='pending', attempts=0, next_attempt=0
                WHERE status='failed' AND is_progress=0
            """).rowcount

    def counts(self):
        result = {}
        for table in ("inbox", "outbox"):
            result[table] = {row[0]: row[1] for row in self.db.execute(
                f"SELECT status, count(*) FROM {table} GROUP BY status"
            )}
        return result
