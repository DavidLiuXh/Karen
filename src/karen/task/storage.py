"""Local CLI task checkpoints and immutable delivery snapshots."""

import fcntl
import json
import os
import sqlite3
import stat
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp

from ..context.passages import narrative
from ..intent import IntentSession
from ..message import messages
from ..model.response import FILE_WRITE_CAPABILITIES, committed_file_operations
from ..tools.pdf_download import CAPABILITY as PDF_DOWNLOAD_CAPABILITY

MAX_FILE_BYTES = 1_048_576
MAX_DELIVERY_FILES = 32


def _history_prose(value):
    # SQLite's json_extract can expose numbers/booleans for old malformed
    # message payloads. Only actual text can participate in retrieval.
    return narrative(value) if isinstance(value, str) else ""


class TaskStorageError(ValueError):
    pass


class TaskStore:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.root.is_symlink():
            raise OSError("Task storage root must be a directory")
        self.root.chmod(0o700)
        self.files = self.root / "deliveries"
        self.files.mkdir(mode=0o700, exist_ok=True)
        if self.files.is_symlink():
            raise OSError("Task deliveries root must be a directory")
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW
        self._lock = os.fdopen(os.open(self.root / "lock", flags, 0o600), "rb+")
        self.db = None
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.root / "tasks.sqlite3"
            if path.is_symlink():
                raise OSError("Task database must be a regular file")
            self.db = sqlite3.connect(path)
            path.chmod(0o600)
            self.db.row_factory = sqlite3.Row
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    session TEXT NOT NULL,
                    closed INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS task_turns (
                    turn_id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL REFERENCES tasks(task_id),
                    turn_no INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    received_at TEXT NOT NULL,
                    state TEXT NOT NULL,
                    was_running INTEGER NOT NULL DEFAULT 0,
                    request_id TEXT,
                    resume_session TEXT,
                    trace_id TEXT,
                    run_id TEXT,
                    error TEXT,
                    deliverables_json TEXT NOT NULL DEFAULT '[]',
                    input_source TEXT,
                    delivery_session TEXT,
                    UNIQUE(task_id, turn_no)
                );
            """)
            with self.db:
                columns = {row["name"] for row in self.db.execute("PRAGMA table_info(task_turns)")}
                for column in ("resume_session", "input_source", "delivery_session",
                               "approval_json", "approved_id", "execution_workflow"):
                    if column not in columns:
                        self.db.execute(f"ALTER TABLE task_turns ADD COLUMN {column} TEXT")
                if "source_row_id" not in columns:
                    self.db.execute("ALTER TABLE task_turns ADD COLUMN source_row_id INTEGER")
                self.db.execute("CREATE UNIQUE INDEX IF NOT EXISTS turn_source ON task_turns(input_source)")
                self.db.execute("CREATE TABLE IF NOT EXISTS task_settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
                self.db.execute("""
                    UPDATE task_turns SET state='interrupted' WHERE state IN ('queued', 'running')
                """)
        except (OSError, sqlite3.Error):
            self.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
        self._lock.close()

    def bind_weixin(self, owner_key):
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO task_settings VALUES ('weixin_owner', ?)", (owner_key,))
            row = self.db.execute("SELECT value FROM task_settings WHERE key='weixin_owner'").fetchone()
            if row["value"] != owner_key:
                raise TaskStorageError("TASK_WEIXIN_OWNER_MISMATCH")

    def settled_input(self, source_key):
        return self.db.execute(
            "SELECT * FROM task_turns WHERE input_source=? AND delivery_session IS NOT NULL",
            (source_key,),
        ).fetchone()

    def summaries(self):
        return self.db.execute("""
            SELECT t.task_id, t.title, t.closed, r.state, r.turn_no, r.run_id, r.error
            FROM tasks t JOIN task_turns r ON r.turn_id = (
                SELECT turn_id FROM task_turns WHERE task_id=t.task_id ORDER BY turn_no DESC LIMIT 1
            )
            ORDER BY t.rowid
        """).fetchall()

    def recent_history_candidates(self, *, project, channel, after, owner_prefix=None, evidence_terms=None):
        """Read titles only after the candidate's project and channel are verified."""
        if channel == "cli" and self.db.execute(
            "SELECT 1 FROM task_settings WHERE key='weixin_owner'"
        ).fetchone() is not None:
            # Legacy shared stores do not retain immutable turn provenance after
            # approval/requeue. Do not infer channel rights from their latest turn.
            return ()
        if channel not in {"cli", "weixin"} or (channel == "weixin" and not owner_prefix):
            return ()
        marker = "weixin" if channel == "weixin" else None
        if evidence_terms and any(evidence_terms):
            return self._content_history_candidates(
                project, marker, after, owner_prefix, evidence_terms,
            )
        return self.db.execute("""
            SELECT t.task_id, t.title, r.turn_no
            FROM tasks t JOIN task_turns r ON r.turn_id = (
                SELECT turn_id FROM task_turns WHERE task_id=t.task_id ORDER BY turn_no DESC LIMIT 1
            )
            WHERE t.closed=0 AND r.state='completed' AND julianday(r.received_at)>=julianday(?)
              AND json_extract(t.session, '$.user_context.project_id') IS ?
              AND json_extract(t.session, '$.user_context.reply_channel') IS ?
              AND NOT EXISTS (
                  SELECT 1 FROM task_turns x WHERE x.task_id=t.task_id AND
                  CASE WHEN ? IS NULL THEN x.input_source IS NOT NULL
                       ELSE x.input_source IS NULL OR instr(x.input_source, ?)<>1 END
              )
            ORDER BY julianday(r.received_at) DESC, t.task_id
            LIMIT 24
        """, (after.isoformat(), project, marker, owner_prefix, owner_prefix)).fetchall()

    def _content_history_candidates(self, project, channel, after, owner_prefix, lanes):
        """Rank scoped content before cutting the shortlist; age only breaks ties."""
        # Distinct pools stop many weak lexical hits from crowding short names
        # out before Python verifies the exact original exchanges. Session routing
        # metadata is not evidence; rank only titles and original exchanges.
        # Apply the same conservative narrative projection used by the Python
        # evidence lanes *before* SQLite's shortlist limit.  Otherwise a file
        # manifest can take a slot even though the later ranker discards it.
        # Register on the connection here so in-memory and restored stores
        # share the exact same implementation (no persisted index migration).
        self.db.create_function("karen_history_prose", 1, _history_prose, deterministic=True)
        lexical, short = (tuple(dict.fromkeys(lane))[:32] for lane in lanes)
        tables, args, rankings = [], [], []
        for name, terms in (("lexical", lexical), ("short", short)):
            if not terms:
                continue
            tables.append(name + "_terms(term) AS (VALUES " + ", ".join("(?)" for _ in terms) + ")")
            args.extend(terms)
            # Scarcer terms help disambiguate an object whose domain words
            # also appear across many identical-looking unrelated tasks.
            rankings.append(f"""
                {name}_hits AS MATERIALIZED (
                    SELECT task_id, evidence_at, term FROM scoped JOIN {name}_terms
                    ON instr(content, term)>0
                ), {name}_frequency AS (
                    SELECT term, count(*) AS frequency FROM {name}_hits GROUP BY term
                ), {name} AS (
                    SELECT task_id FROM {name}_hits JOIN {name}_frequency USING(term)
                    GROUP BY task_id ORDER BY
                        SUM(1.0 * length(term) * length(term) / frequency) DESC,
                        MAX(julianday(evidence_at)) DESC, task_id LIMIT 12
                )
            """)
        matched = " UNION ".join("SELECT task_id FROM " + name for name, terms in (
            ("lexical", lexical), ("short", short),
        ) if terms)
        sql = "WITH " + ", ".join(tables) + """, scoped AS MATERIALIZED (
            SELECT t.task_id, t.title, latest.turn_no, latest.state, success.received_at AS evidence_at,
                   success.text AS evidence_question,
                   json_extract(success.deliverables_json, '$[0].text') AS evidence_answer,
                   lower(CASE WHEN latest.state='completed' THEN t.title || ' ' || coalesce((
                       SELECT group_concat(CASE WHEN role='assistant'
                                THEN karen_history_prose(coalesce(content, ''))
                                ELSE content END, char(10))
                       FROM (
                           SELECT CASE WHEN json_type(value, '$.content')='text'
                                       THEN json_extract(value, '$.content') ELSE '' END AS content,
                                  json_extract(value, '$.role') AS role,
                                  lag(json_extract(value, '$.role')) OVER (ORDER BY key) AS previous_role,
                                  lead(json_extract(value, '$.role')) OVER (ORDER BY key) AS next_role
                           FROM json_each(t.session, '$.messages')
                       ) WHERE (role='user' AND next_role='assistant')
                            OR (role='assistant' AND previous_role='user')
                   ), '') ELSE (
                       SELECT group_concat(h.text || ' ' ||
                           karen_history_prose(CASE WHEN json_type(h.deliverables_json, '$[0].text')='text'
                               THEN json_extract(h.deliverables_json, '$[0].text') ELSE '' END), ' ')
                       FROM task_turns h WHERE h.task_id=t.task_id AND h.state='completed'
                   ) END) AS content
            FROM tasks t JOIN task_turns latest ON latest.turn_id = (
                SELECT turn_id FROM task_turns WHERE task_id=t.task_id ORDER BY turn_no DESC LIMIT 1
            )
            JOIN task_turns success ON success.turn_id = (
                SELECT turn_id FROM task_turns WHERE task_id=t.task_id AND state='completed'
                ORDER BY turn_no DESC LIMIT 1
            )
            WHERE t.closed=0 AND latest.state IN ('completed', 'failed')
              AND json_extract(t.session, '$.user_context.project_id') IS ?
              AND json_extract(t.session, '$.user_context.reply_channel') IS ?
              AND NOT EXISTS (
                  SELECT 1 FROM task_turns x WHERE x.task_id=t.task_id AND
                  CASE WHEN ? IS NULL THEN x.input_source IS NOT NULL
                       ELSE x.input_source IS NULL OR instr(x.input_source, ?)<>1 END
              )
        ), """ + ", ".join(rankings) + """, recent AS (
            SELECT task_id FROM scoped WHERE state='completed' AND julianday(evidence_at)>=julianday(?)
            ORDER BY julianday(evidence_at) DESC, task_id LIMIT 8
        )
        SELECT task_id,title,turn_no,state,evidence_question,evidence_answer FROM scoped
        WHERE task_id IN (""" + matched + """ UNION SELECT task_id FROM recent)
        ORDER BY julianday(evidence_at) DESC, task_id"""
        return self.db.execute(sql, (*args, project, channel, owner_prefix, owner_prefix,
                                     after.isoformat())).fetchall()

    def session(self, task_id):
        row = self.db.execute("SELECT session FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return IntentSession.model_validate_json(row["session"])

    def history(self, task_id):
        return self.db.execute(
            "SELECT * FROM task_turns WHERE task_id=? ORDER BY turn_no", (task_id,)
        )

    def reminder_request_id(self, schedule_id):
        prefix = f"{messages.SCHEDULE_CREATED}\n[{schedule_id}] "
        rows = self.db.execute("""
            SELECT json_extract(session,'$.request_id') FROM tasks
            WHERE json_extract(session,'$.routing.schedule_reminder')=1
              AND substr(json_extract(session,'$.reply'),1,length(?))=?
            LIMIT 2
        """, (prefix, prefix)).fetchall()
        return rows[0][0] if len(rows) == 1 else None

    def latest_turn(self, task_id):
        return self.db.execute("""
            SELECT turn_id, text, received_at, state, was_running, run_id, trace_id,
                   approval_json, approved_id, input_source, source_row_id
            FROM task_turns WHERE task_id=? ORDER BY turn_no DESC LIMIT 1
        """, (task_id,)).fetchone()

    def requeue(self, task_id, turn_id, *, run_id=None, source_key=None, source_row_id=None,
                approval_id=None):
        with self.db:
            changed = self.db.execute("""
                UPDATE task_turns SET state='queued', input_source=?, source_row_id=?,
                    delivery_session=NULL, approved_id=COALESCE(?, approved_id)
                WHERE task_id=? AND turn_id=?
                  AND ((? IS NULL AND state='interrupted') OR
                    (state='waiting_approval' AND json_extract(approval_json, '$.approval_id')=?))
                  AND (was_running=0 OR (run_id=? AND resume_session IS NOT NULL))
                  AND turn_no=(SELECT MAX(turn_no) FROM task_turns WHERE task_id=?)
            """, (source_key, source_row_id, approval_id, task_id, turn_id, approval_id,
                  approval_id, run_id, task_id))
            if changed.rowcount != 1:
                raise ValueError("TASK_NOT_WAITING")

    def approved_call(self, turn_id, approval_id):
        return self.db.execute("""
            SELECT 1 FROM task_turns WHERE turn_id=? AND state='running' AND approved_id=?
        """, (turn_id, approval_id)).fetchone() is not None

    def reject_approval(self, turn_id, approval_id, answer):
        with self.db:
            changed = self.db.execute("""
                UPDATE task_turns SET state='cancelled', approved_id=NULL, resume_session=NULL,
                    deliverables_json=?
                WHERE turn_id=? AND state='waiting_approval'
                    AND json_extract(approval_json, '$.approval_id')=?
            """, (json.dumps([{"kind": "text", "text": answer}], ensure_ascii=False),
                  turn_id, approval_id))
            return changed.rowcount == 1

    def link_run(self, task_id, turn_id, run_id, session, trace_id, *, workflow=None):
        with self.db:
            changed = self.db.execute("""
                UPDATE task_turns SET run_id=?, trace_id=?, request_id=?, resume_session=?,
                    execution_workflow=?
                WHERE task_id=? AND turn_id=? AND state='running' AND run_id IS NULL
            """, (run_id, trace_id, session.request_id, session.model_dump_json(),
                  json.dumps(workflow) if workflow is not None else None, task_id, turn_id))
            if changed.rowcount != 1:
                raise TaskStorageError("TASK_RUN_LINK_FAILED")

    def execution_session(self, turn_id):
        row = self.db.execute(
            "SELECT resume_session FROM task_turns WHERE turn_id=?", (turn_id,)
        ).fetchone()
        return IntentSession.model_validate_json(row["resume_session"])

    def execution_workflow(self, turn_id):
        row = self.db.execute(
            "SELECT execution_workflow FROM task_turns WHERE turn_id=?", (turn_id,)
        ).fetchone()
        if row is not None and row["execution_workflow"] is not None:
            return json.loads(row["execution_workflow"])

    def interrupted_suffix(self, task_id):
        return self.db.execute("""
            SELECT turn_id, text, was_running FROM task_turns
            WHERE task_id=? AND turn_no > COALESCE((
                SELECT MAX(turn_no) FROM task_turns WHERE task_id=? AND state!='interrupted'
            ), 0) ORDER BY turn_no
        """, (task_id, task_id))

    def enqueue(self, task_id, title, session, turn_id, text, received_at, turn_no, *,
                source_key=None, source_row_id=None):
        with self.db:
            if turn_no == 1:
                self.db.execute(
                    "INSERT INTO tasks(task_id, title, session) VALUES (?, ?, ?)",
                    (task_id, title, session.model_dump_json()),
                )
            self.db.execute("""
                INSERT INTO task_turns(turn_id, task_id, turn_no, text, received_at, state,
                                       input_source, source_row_id)
                VALUES (?, ?, ?, ?, ?, 'queued', ?, ?)
            """, (turn_id, task_id, turn_no, text, received_at.isoformat(), source_key, source_row_id))

    def start(self, turn_id):
        with self.db:
            self.db.execute(
                "UPDATE task_turns SET state='running', was_running=1 WHERE turn_id=?", (turn_id,)
            )

    def settle(self, task_id, turn_id, session, state, *, trace_id=None, run_id=None,
               error=None, deliverables=(), approval=None):
        serialized = session.model_dump_json()
        with self.db:
            self.db.execute("UPDATE tasks SET session=? WHERE task_id=?", (serialized, task_id))
            self.db.execute("""
                UPDATE task_turns SET state=?,
                    request_id=CASE WHEN ?='interrupted' THEN request_id ELSE ? END,
                    resume_session=CASE WHEN ? IN ('interrupted', 'waiting_approval') THEN resume_session END,
                    approved_id=CASE WHEN ?='interrupted' THEN approved_id END,
                    approval_json=COALESCE(?, approval_json),
                    trace_id=COALESCE(?, trace_id), run_id=COALESCE(?, run_id), error=?,
                    delivery_session=CASE WHEN input_source IS NOT NULL AND ?!='interrupted' THEN ? END,
                    deliverables_json=? WHERE turn_id=?
            """, (state, state, session.request_id, state, state,
                  json.dumps(approval, ensure_ascii=False) if approval else None, trace_id, run_id, error,
                  state, serialized, json.dumps(deliverables, ensure_ascii=False), turn_id))

    def cancel_waiting(self, task_id, session):
        with self.db:
            self.db.execute("UPDATE tasks SET session=? WHERE task_id=?",
                            (session.model_dump_json(), task_id))
            self.db.execute("""
                UPDATE task_turns SET state='cancelled' WHERE turn_id=(
                    SELECT turn_id FROM task_turns WHERE task_id=? ORDER BY turn_no DESC LIMIT 1
                )
            """, (task_id,))

    def finish(self, task_id):
        with self.db:
            self.db.execute("UPDATE tasks SET closed=1 WHERE task_id=?", (task_id,))

    def read_snapshot(self, task_id, turn_id, entry):
        if entry.get("storage") == "path_only":
            raise OSError("This delivery has no backup")
        relative = Path(entry["relative_path"])
        if (relative.is_absolute() or len(relative.parts) != 4
                or relative.parts[:2] != (task_id, turn_id) or ".." in relative.parts
                or relative.name != entry["name"]):
            raise OSError("invalid delivery path")
        content = _read_delivery(self.files, relative)
        if len(content) > MAX_FILE_BYTES:
            raise OSError("delivery exceeds read limit")
        return content

    def recover_deliveries(self, task_id, run_id, paths):
        """Stage missing delivered files for local tools, leaving saved snapshots intact."""
        row = self.db.execute("""
            SELECT turn_id, deliverables_json FROM task_turns
            WHERE task_id=? AND run_id=? AND state='completed' ORDER BY turn_no DESC LIMIT 1
        """, (task_id, run_id)).fetchone()
        if row is None:
            return {}
        entries = json.loads(row["deliverables_json"])
        recovered = {}
        for source in dict.fromkeys(paths[:MAX_DELIVERY_FILES]):
            original = Path(source)
            try:
                if original.is_file() or not original.is_absolute():
                    continue
                candidates = [
                    entry for entry in entries
                    if entry.get("kind") == "file" and entry.get("available")
                    and entry.get("storage") != "path_only"
                    and (entry.get("source_path") == source or (
                        not entry.get("source_path") and entry.get("name") == original.name
                        and sum(Path(path).name == original.name for path in paths) == 1
                    ))
                ]
                if len(candidates) != 1:
                    continue
                relative = Path(candidates[0]["relative_path"])
                if (relative.parts[:2] != (task_id, row["turn_id"])
                        or ".." in relative.parts or relative.name != original.name):
                    continue
                content = _read_delivery(self.files, relative)
                if len(content) > MAX_FILE_BYTES:
                    continue
                directory = Path(mkdtemp(prefix="karen-recovered-", dir=Path("/tmp").resolve()))
                target = directory / original.name
                try:
                    _write_delivery(target, content)
                except OSError:
                    directory.rmdir()
                    raise
                recovered[source] = str(target)
            except (OSError, ValueError, RuntimeError, KeyError):
                continue
        return recovered

    def snapshot(self, task_id, turn_id, result):
        """Copy explicitly returned files while the execution's write leases are held."""
        # Only accept identifiers generated by TaskManager for destination names.
        if len(task_id) != 8 or not all(c in "0123456789abcdef" for c in task_id):
            return ()
        if len(turn_id) != 32 or not all(c in "0123456789abcdef" for c in turn_id):
            return ()
        paths = result.outputs.get("files")
        if not isinstance(paths, list) or not paths:
            return ()
        written = set()
        path_only = {}
        for capability, output in committed_file_operations(result):
            if type(output.get("bytes_written")) is not int:
                continue
            if capability in FILE_WRITE_CAPABILITIES:
                written.add(output["path"])
            elif capability == PDF_DOWNLOAD_CAPABILITY:
                path_only[output["path"]] = output["bytes_written"]
        root = Path("/tmp").resolve()
        entries = []
        seen = set()
        for value in paths[:MAX_DELIVERY_FILES]:
            if not isinstance(value, str) or value in seen:
                continue
            seen.add(value)
            source = Path(value)
            name = source.name or "file"
            entry = {"kind": "file", "name": name, "available": False}
            if value in path_only and source.is_absolute() and source.suffix.lower() == ".pdf":
                entry.update(storage="path_only", source_path=value, size_bytes=path_only[value])
                try:
                    entry["available"] = (source.resolve() == source and source.is_file()
                                          and source.stat().st_size == path_only[value])
                except (OSError, RuntimeError, ValueError):
                    pass
                entries.append(entry)
                continue
            try:
                if value in written and source.is_relative_to(root) and source.resolve() == source:
                    relative = Path(task_id) / turn_id / str(len(entries) + 1) / name
                    target = self.files / relative
                    if not target.is_file():
                        content = _read_delivery(root, source.relative_to(root))
                        if len(content) > MAX_FILE_BYTES:
                            raise OSError("delivery exceeds write limit")
                        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                        _write_delivery(target, content)
                    entry.update(available=True, relative_path=str(relative),
                                 size_bytes=target.stat().st_size, source_path=value)
            except (OSError, ValueError, RuntimeError):
                pass
            entries.append(entry)
        if len(paths) > MAX_DELIVERY_FILES:
            entries.append({"kind": "file_limit"})
        return tuple(entries)


def _read_delivery(root, relative):
    """Open inside the permitted directory without following replaced path components."""
    directory_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    directory = os.open(root, directory_flags)
    try:
        for part in relative.parts[:-1]:
            child = os.open(part, directory_flags, dir_fd=directory)
            os.close(directory)
            directory = child
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        fd = os.open(relative.name, flags, dir_fd=directory)
        with os.fdopen(fd, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError("non-regular delivery")
            return stream.read(MAX_FILE_BYTES + 1)
    finally:
        os.close(directory)


def _write_delivery(target, content):
    with NamedTemporaryFile(dir=target.parent, prefix=".delivery-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
