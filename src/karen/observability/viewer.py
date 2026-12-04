"""Loopback inspector with explicit reusable workflow controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import threading
import unicodedata
import webbrowser
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer as FileObserver
from watchdog.observers.polling import PollingObserver

from ..message import messages
from ..workflow.storage import Storage
from .checks import check_trace
from .recorder import sanitize

IDENTIFIER = re.compile(r"[a-f0-9]{32}")
DEFAULT_PORT = 8765


def trace_timing(events):
    """Separate recorded clarification gaps from per-turn reranking spans."""
    turns = {}
    for event in events:
        if event.get("stage") == "turn" and event.get("request_id"):
            turns[event.get("trace_id")] = event["request_id"]
    inputs = {}
    for event in events:
        trace = event.get("trace_id")
        if trace in turns and event.get("event_type") in {"input.received", "turn.input"}:
            inputs.setdefault(trace, event["timestamp_utc"])
    waits, reranking = [], []
    starts = {(e.get("trace_id"), e.get("span_id")): e for e in events
              if e.get("event_type") == "span.started"}
    for event in events:
        if event.get("event_type") != "span.finished":
            continue
        trace = event.get("trace_id")
        if (event.get("stage") == "turn"
                and event.get("data", {}).get("outcome") == "needs_clarification"):
            start = event["timestamp_utc"]
            following = sorted(t for other, t in inputs.items()
                               if other != trace and turns[other] == turns.get(trace) and t > start)
            end = following[0] if following else None
            try:
                duration = ((datetime.fromisoformat(end) - datetime.fromisoformat(start))
                            .total_seconds() * 1000) if end else None
            except (TypeError, ValueError):
                duration = None
            waits.append({"trace_id": trace, "start_utc": start, "end_utc": end,
                          "duration_ms": duration})
        if event.get("stage") == "memory.recall.rank":
            start = starts.get((trace, event.get("span_id")))
            degraded = any(e.get("trace_id") == trace and
                           e.get("span_id") == event.get("span_id") and
                           e.get("event_type") == "memory.degraded" for e in events)
            reranking.append({
                "trace_id": trace,
                "start_utc": start.get("timestamp_utc") if start else None,
                "end_utc": event["timestamp_utc"],
                "duration_ms": event.get("duration_ms"),
                "status": "degraded" if degraded else event.get("status"),
            })
    return {"clarification_waits": waits, "reranking": reranking}


@dataclass
class EventWindow:
    start: int
    end: int
    identity: tuple[int, int]
    size: int
    stamp: tuple[int, int]
    lines: list
    offset: int
    unfinished: bool


class TraceStore:
    def __init__(self, root_dir):
        self.root_dir = Path(root_dir).expanduser().absolute()
        self.runs_dir = self.root_dir.parent / "runs"
        self._event_windows = OrderedDict()
        self._event_bytes = 0
        self._workflow_processes = set()

    def living_workflow_processes(self):
        living = []
        for pid in self._workflow_processes:
            try:
                os.kill(pid, 0)
            except OSError:
                continue
            living.append(pid)
        return sorted(living)

    def _open(self, path):
        # Only observation files and the sibling engine recording directory are readable.
        path = Path(path)
        resolved = path.resolve()
        allowed = next(
            (
                root
                for root in (self.root_dir, self.runs_dir)
                if resolved.is_relative_to(root.resolve())
            ),
            None,
        )
        if allowed is None:
            raise ValueError("OUTSIDE_OBSERVATION_ROOT")
        if any(
            p.is_symlink()
            for p in [path, *path.parents]
            if p == allowed or p.is_relative_to(allowed)
        ):
            raise ValueError("SYMLINK_RECORD")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        return os.fdopen(fd, "rb")

    def _read(self, path, limit):
        with self._open(path) as handle:
            data = handle.read(limit + 1)
        return data[:limit], len(data) > limit

    def _json(self, path, limit=1024 * 1024):
        try:
            raw, partial = self._read(path, limit)
            if partial:
                return {"unavailable": "file_budget_limit", "partial": True}
            document = json.loads(raw)
            if not isinstance(document, dict):
                raise ValueError("Invalid document")
            return sanitize(document)
        except (OSError, ValueError):
            return {"unavailable": "missing_or_invalid_record"}

    def _events(self, path, limit=2 * 1024 * 1024, *, tail=False):
        key = (Path(path), limit, tail)
        previous = self._event_windows.pop(key, None)
        if previous:
            self._event_bytes -= previous.end - previous.start
        try:
            info = key[0].stat(follow_symlinks=False)
            identity = info.st_dev, info.st_ino
            size = info.st_size
            stamp = info.st_mtime_ns, info.st_ctime_ns
            start = max(0, size - limit) if tail else 0
            end = size if tail else min(size, limit)
            unchanged = previous and previous.size == size and previous.stamp == stamp
            reusable = (
                previous and previous.identity == identity
                and (unchanged or size > previous.size)
                and previous.offset >= start
            )
            lines, offset, unfinished = [], start, False
            if reusable:
                offset, unfinished = previous.offset, previous.unfinished
                lines = previous.lines
                if start != previous.start:
                    lines = [(position, event) for position, event in lines if position > start]
            if not reusable or end != previous.end:
                with self._open(path) as handle:
                    handle.seek(offset)
                    raw = handle.read(end - offset)
                if tail and offset == start and start:
                    skipped, separator, raw = raw.partition(b"\n")
                    if separator:
                        offset += len(skipped) + 1
                    else:
                        raw = skipped
                complete = raw.split(b"\n")
                unfinished = bool(complete.pop())
                for line in complete:
                    lines.append((offset, self._parse_event(line)))
                    offset += len(line) + 1
        except (OSError, ValueError):
            return [], {"unavailable": True, "partial": False, "invalid_lines": 0}
        self._event_windows[key] = EventWindow(
            start, end, identity, size, stamp, lines, offset, unfinished,
        )
        self._event_bytes += end - start
        while self._event_bytes > 32 * 1024 * 1024 or len(self._event_windows) > 4096:
            _, evicted = self._event_windows.popitem(last=False)
            self._event_bytes -= evicted.end - evicted.start
        events = [event for _, event in lines if event is not None]
        return events, {
            "partial": size > limit,
            "invalid_lines": len(lines) - len(events),
            "unfinished_tail": unfinished,
        }

    @staticmethod
    def _parse_event(line):
        try:
            event = json.loads(line)
            if (
                isinstance(event, dict)
                and isinstance(event.get("event_type"), str)
                and isinstance(event.get("timestamp_utc"), str)
                and ("data" not in event or isinstance(event["data"], dict))
            ):
                return sanitize(event)
        except (ValueError, UnicodeDecodeError):
            pass
        return None

    def _files(self, limit=300):
        directory = self.root_dir / "traces"
        if not directory.exists() or directory.is_symlink():
            return [], False
        paths = [
            p
            for p in directory.glob("*.jsonl")
            if IDENTIFIER.fullmatch(p.stem) and not p.is_symlink()
        ]
        paths.sort(key=lambda p: p.stat().st_mtime if not p.is_symlink() else 0, reverse=True)
        return paths[:limit], limit is not None and len(paths) > limit

    def task_execution(self, task_id=None, *, excerpts=(), prefer_completed=False):
        """Resolve a displayed ID or uniquely quoted executed task."""
        if task_id is not None and not re.fullmatch(r"[a-f0-9]{8}", task_id):
            return None

        def normalize(text):
            return "".join(unicodedata.normalize("NFKC", text).casefold().split())

        quoted = {normalize(text).strip(".,!?，。！？") for text in excerpts}
        quoted = {text for text in quoted if len(text) >= 12}
        if task_id is None and not quoted:
            return None
        paths, _ = self._files()
        matches = {}

        def completed(event):
            data = event["data"]
            return data.get("execution_status") == "COMPLETED" and data.get("output_complete") is True

        def priority(event):
            return prefer_completed and completed(event), event["timestamp_utc"]

        for path in paths:
            head, coverage = self._events(path, 8 * 1024)
            matching_excerpts = set()
            if task_id is not None:
                if not any(e.get("task_id") == task_id for e in head):
                    continue
            else:
                original = next(
                    (e.get("data", {}).get("text") for e in head if e["event_type"] == "input.received"),
                    None,
                )
                if not isinstance(original, str):
                    continue
                original = normalize(original)
                matching_excerpts = {text for text in quoted if text in original}
                if not matching_excerpts:
                    continue
            events = head
            if coverage["partial"]:
                tail, _ = self._events(path, 128 * 1024, tail=True)
                events = [*head, *tail]
            for event in events:
                run_id = event.get("data", {}).get("run_id")
                recorded_task = event.get("task_id")
                if (
                    event["event_type"] == "execution.result"
                    and isinstance(recorded_task, str)
                    and re.fullmatch(r"[a-f0-9]{8}", recorded_task)
                    and (task_id is None or recorded_task == task_id)
                    and event.get("request_id")
                    and isinstance(run_id, str)
                    and IDENTIFIER.fullmatch(run_id)
                ):
                    latest, found = matches.get(recorded_task, (None, set()))
                    if latest is None or priority(event) > priority(latest):
                        latest = event
                    matches[recorded_task] = (latest, found | matching_excerpts)
        if task_id is None and len(matches) > 1:
            # A second quoted instruction can disambiguate a shared topic.
            supported = set().union(*(found for _, found in matches.values()))
            matches = {key: value for key, value in matches.items() if value[1] == supported}
        if len(matches) != 1:
            return None
        task_id, (latest, _) = next(iter(matches.items()))
        run_id = latest["data"]["run_id"]
        goal = self._json(self.runs_dir / run_id / "goal.json", 256 * 1024)
        if goal.get("request_id") != latest["request_id"] or not goal.get("objective"):
            return None
        goal_summary = {key: goal[key] for key in ("objective", "inputs", "success_criteria") if key in goal}
        goal_summary.update({
            key: latest["data"][key] for key in ("execution_status", "output_complete")
            if key in latest["data"]
        })
        if prefer_completed and completed(latest):
            outputs = latest["data"].get("outputs")
            files = outputs.get("files") if isinstance(outputs, dict) else None
            if isinstance(files, list):
                goal_summary["delivered_files"] = [path for path in files if isinstance(path, str)]
        context = goal.get("context")
        conversation = context.get("conversation", []) if isinstance(context, dict) else []
        return {
            "task_id": task_id,
            "request_id": latest["request_id"],
            "run_id": run_id,
            "occurred_at": latest["timestamp_utc"],
            "goal": goal_summary,
            "conversation": conversation if isinstance(conversation, list) else [],
        }

    def tasks(self, *, limit=None):
        paths, limited = self._files(None if limit is not None else 300)
        tasks, gaps, channel_events, workflow_events, total_bytes = [], [], [], [], 0
        for index, path in enumerate(paths):
            if index >= 300 or total_bytes >= 8 * 1024 * 1024:
                limited = True
                if limit is None or len(tasks) > limit:
                    break
                # Background traces can fill the normal scan budget. Look for task
                # roots in older file headers to fill the requested page.
                header, _ = self._events(path, 4096)
                if not header or header[0].get("stage") not in {"input", "turn", "task.turn"}:
                    continue
            events, coverage = self._events(path, 128 * 1024)
            if coverage["partial"]:
                tail, _ = self._events(path, 64 * 1024, tail=True)
                events.extend(tail)
            total_bytes += min(path.stat().st_size, 128 * 1024)
            channel_events.extend(e for e in events if e["event_type"].startswith("weixin."))
            workflow_events.extend(
                e
                for e in events
                if e.get("stage", "").startswith("workflow.")
                or e["event_type"].startswith("workflow.")
            )
            roots = [e for e in events if e.get("stage") in {"input", "turn"}]
            started = next(
                (
                    e
                    for e in roots
                    if e.get("stage") == "turn" and e.get("event_type") == "span.started"
                ),
                None,
            )
            started = started or next(
                (e for e in roots if e.get("event_type") == "span.started"), None
            )
            if not started:
                continue
            finished = next(
                (e for e in reversed(roots) if e.get("event_type") == "span.finished"), None
            )
            request = next(
                (e for e in events if e.get("event_type") in {"turn.input", "input.received"}), {}
            )
            if (
                not request
                and not finished
                and started["stage"] == "input"
                and not coverage["invalid_lines"]
                and not coverage["unfinished_tail"]
            ):
                # The asynchronous writer can expose span.started before input.received.
                # Wait for the input record instead of publishing a transient blank task.
                continue
            tasks.append(
                {
                    "trace_id": path.stem,
                    "task_id": started.get("task_id"),
                    "request_id": started.get("request_id"),
                    "conversation_id": started.get("conversation_id"),
                    "turn_id": started.get("turn_id"),
                    "timestamp_utc": roots[0]["timestamp_utc"],
                    "input": request.get("data", {}).get("text", ""),
                    "status": finished.get("status") if finished else "nonterminal",
                    "outcome": finished.get("data", {}).get("outcome") if finished else None,
                    "duration_ms": finished.get("duration_ms") if finished else None,
                    "stage": events[-1].get("stage") if events else None,
                    "degraded": any(e.get("status") == "degraded" for e in events),
                    "coverage": coverage,
                }
            )
        directory = self.root_dir / "traces"
        for path in list(directory.glob("*.health.json"))[:300] if directory.exists() else []:
            health = self._json(path, 4096)
            if health.get("dropped") or health.get("write_failures"):
                gaps.append(health)
        tasks.sort(key=lambda t: t["timestamp_utc"], reverse=True)
        channel_events.sort(key=lambda e: e["timestamp_utc"], reverse=True)
        return {
            "tasks": tasks[:limit] if limit is not None else tasks,
            "has_more": limit is not None and limit < len(tasks),
            "channel_events": channel_events[:20],
            "workflows": self.workflows(workflow_events),
            "coverage": {"partial": limited, "gaps": gaps},
        }

    def workflows(self, events):
        jobs = {}
        for event in sorted(events, key=lambda e: (e["timestamp_utc"], e.get("seq", 0))):
            data = event.get("data", {})
            job_id = event.get("job_id") or data.get("job_id")
            if not job_id:
                continue
            job = jobs.setdefault(
                job_id,
                {
                    "job_id": job_id,
                    "source_trace_id": event.get("source_trace_id") or event.get("trace_id"),
                },
            )
            job["timestamp_utc"] = event["timestamp_utc"]
            job["process_session_id"] = event.get("process_session_id")
            if event.get("stage") == "workflow.job":
                job["trace_id"] = event.get("trace_id")
                if event["event_type"] == "span.finished":
                    job["state"] = data.get(
                        "state", "cancelled" if event.get("status") == "cancelled" else "failed"
                    )
                    job["duration_ms"] = event.get("duration_ms")
            for field in ("state", "pid", "queue_ms", "reason"):
                if field in data:
                    job[field] = data[field]
        self._workflow_processes = set()
        for job in jobs.values():
            if job.get("state") in {"queued", "running"}:
                try:
                    pid = int(job.get("pid", 0))
                    if pid <= 0:
                        raise ValueError("unknown_process")
                    session = job.get("process_session_id", "")
                    if (
                        IDENTIFIER.fullmatch(session or "")
                        and (self.root_dir / "traces" / f"{session}.health.json").exists()
                    ):
                        raise ValueError("closed_process")
                    os.kill(pid, 0)
                    self._workflow_processes.add(pid)
                except (OSError, ValueError):
                    job["state"] = "interrupted_unknown"
        root = self.root_dir.parent / "workflows"
        index = root / "index.sqlite"
        definitions, coverage = [], {}
        if index.exists():
            try:
                if root.is_symlink() or index.is_symlink():
                    raise ValueError("SYMLINK_WORKFLOW_INDEX")
                with sqlite3.connect(index.as_uri() + "?mode=ro", uri=True, timeout=0.1) as db:
                    db.row_factory = sqlite3.Row
                    definitions = [
                        dict(row)
                        for row in db.execute(
                            "SELECT workflow_id,version,status,name,created_at,uses,last_used,source_run_id "
                            "FROM workflows WHERE status<>'deleted' ORDER BY created_at DESC LIMIT 101"
                        )
                    ]
                coverage["partial"] = len(definitions) > 100
                definitions = sanitize(definitions[:100])
            except (OSError, ValueError, sqlite3.Error):
                coverage["unavailable"] = True
        return {
            "jobs": list(reversed(list(jobs.values())))[:100],
            "definitions": definitions,
            "coverage": coverage,
        }

    def trace(self, trace_id):
        if not IDENTIFIER.fullmatch(trace_id):
            raise ValueError("INVALID_TRACE_ID")
        path = self.root_dir / "traces" / f"{trace_id}.jsonl"
        events, coverage = self._events(path)
        root = next((e for e in events if e.get("stage") == "turn"), None)
        if root is None:
            return {
                "trace_id": trace_id,
                "request_id": None,
                "events": events,
                "coverage": coverage,
                "runs": [],
                "checks": check_trace(events, coverage),
                "timing": trace_timing(events),
            }
        request_id = root.get("request_id")
        paths, partial = self._files()
        scanned = 0
        for other in paths:
            if other == path:
                continue
            if scanned >= 8 * 1024 * 1024:
                partial = True
                break
            initial, _ = self._events(other, 128 * 1024)
            other_root = next((e for e in initial if e.get("stage") == "turn"), None)
            if other_root is None and initial and initial[0].get("stage") != "input":
                other_root = initial[0]
            if other_root and (
                other_root.get("request_id") == request_id
                or (root.get("task_id") and other_root.get("task_id") == root["task_id"]
                    and (
                        other_root.get("process_session_id") == root.get("process_session_id")
                        or (root.get("conversation_id")
                            and other_root.get("conversation_id") == root["conversation_id"])
                    ))
                or other_root.get("source_trace_id") == trace_id
            ):
                extra, state = self._events(other, 512 * 1024)
                scanned += min(other.stat().st_size, 512 * 1024)
                # Include all clarification turns and their independently timed background work.
                events.extend(extra)
                coverage["partial"] |= state["partial"]
                coverage["invalid_lines"] += state["invalid_lines"]
                coverage["unfinished_tail"] |= state.get("unfinished_tail", False)
            else:
                scanned += min(other.stat().st_size, 128 * 1024)
        coverage["partial"] |= partial
        sessions = {e.get("process_session_id") for e in events}
        coverage["process_health"] = [
            self._json(self.root_dir / "traces" / f"{sid}.health.json", 4096)
            for sid in sessions
            if isinstance(sid, str) and IDENTIFIER.fullmatch(sid)
        ]
        coverage["dropped"] = max(
            (e.get("coverage", {}).get("dropped", 0) for e in events), default=0
        )
        coverage["write_failures"] = max(
            (e.get("coverage", {}).get("write_failures", 0) for e in events), default=0
        )
        request_ids = {e.get("request_id") for e in events if e.get("stage") == "turn"}
        request_ids.discard(None)
        runs, engine_coverage = self._runs(request_ids)
        coverage["engine"] = engine_coverage
        for run in runs:
            for event in run.pop("events", []):
                events.append(
                    {
                        **event,
                        "origin": "engine",
                        "stage": "execution." + event.get("phase", "unknown"),
                        "data": {
                            k: v
                            for k, v in event.items()
                            if k not in {"timestamp_utc", "event_type"}
                        },
                    }
                )
        events.sort(key=lambda e: (e.get("timestamp_utc", ""), e.get("seq", 0)))
        return {
            "trace_id": trace_id,
            "request_id": request_id,
            "task_id": root.get("task_id"),
            "events": events,
            "coverage": coverage,
            "runs": runs,
            "checks": check_trace(events, coverage),
            "timing": trace_timing(events),
        }

    def _runs(self, request_ids):
        directory = self.runs_dir
        if not directory.exists() or directory.is_symlink():
            return [], {"available": False, "reason": "observation_runs_directory_unavailable"}
        paths = [
            p for p in directory.iterdir() if IDENTIFIER.fullmatch(p.name) and not p.is_symlink()
        ]
        paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        found = []
        scanned, read_bytes, limited = 0, 0, len(paths) > 300
        for path in paths[:300]:
            if read_bytes >= 8 * 1024 * 1024 or len(found) >= 8:
                limited = True
                break
            scanned += 1
            try:
                read_bytes += min((path / "goal.json").stat().st_size, 1024 * 1024)
            except OSError:
                pass
            goal = self._json(path / "goal.json")
            if goal.get("request_id") not in request_ids:
                continue
            manifest = self._json(path / "manifest.json")
            events, coverage = self._events(path / "events.jsonl")
            graph = self._json(path / "graph.json")
            # Only outputs actually referenced by recorded node-return events are read.
            artifacts = {}
            for event in events:
                ref = event.get("payload_ref")
                if isinstance(ref, str) and re.fullmatch(r"artifacts/[A-Za-z0-9_.-]+\.json", ref):
                    if len(artifacts) < 30:
                        artifacts[ref] = self._json(path / ref, 64 * 1024)
            found.append(
                {
                    "run_id": path.name,
                    "manifest": manifest,
                    "events": events,
                    "goal": goal,
                    "graph": graph,
                    "policy": self._json(path / "policy.json", 64 * 1024),
                    "result": self._json(path / "result.json")
                    if manifest.get("terminal")
                    else None,
                    "artifacts": artifacts,
                    "coverage": coverage,
                }
            )
        return found, {
            "available": True,
            "partial": limited,
            "scanned_runs": scanned,
        }


class ObservationChanges(FileSystemEventHandler):
    def __init__(self, store):
        parent = store.root_dir.parent.resolve()
        self.traces = parent / store.root_dir.name / "traces"
        self.runs = parent / "runs"
        self.workflows = parent / "workflows"
        self.lock = threading.Lock()
        self.list_version = self.detail_version = uuid4().hex

    def invalidate(self, *, tasks, detail):
        version = uuid4().hex
        with self.lock:
            if tasks:
                self.list_version = version
            if detail:
                self.detail_version = version

    def version(self, *, detail):
        with self.lock:
            return self.detail_version if detail else self.list_version

    def on_any_event(self, event):
        if event.event_type not in {"created", "deleted", "modified", "moved", "closed"}:
            return
        if event.is_directory and event.event_type == "modified":
            return  # Directory writes also emit a change for the affected entry.
        tasks_changed = detail_changed = False
        for name in filter(None, (event.src_path, event.dest_path)):
            path = Path(name)
            traces = path.is_relative_to(self.traces)
            runs = path.is_relative_to(self.runs)
            workflows = path in {
                self.workflows / "index.sqlite", self.workflows / "index.sqlite-wal",
            }
            if event.is_directory:
                traces |= self.traces.is_relative_to(path)
                runs |= self.runs.is_relative_to(path)
                workflows |= self.workflows.is_relative_to(path)
            tasks_changed |= traces or workflows
            detail_changed |= traces or runs
        if tasks_changed or detail_changed:
            self.invalidate(tasks=tasks_changed, detail=detail_changed)


def create_server(root_dir, *, port=DEFAULT_PORT):
    store = TraceStore(root_dir)
    read_lock = threading.Lock()
    changes = ObservationChanges(store)
    watcher = FileObserver()
    asset = Path(__file__).with_name("dashboard.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError):
                # Browsers can cancel polling requests during refresh or navigation.
                # Cover headers and error responses as well as successful bodies.
                self.close_connection = True

        def do_POST(self):
            host = self.headers.get("Host", "")
            allowed = {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }
            if host not in allowed or self.headers.get("Origin") != "http://" + host:
                self.send_error(403)
                return
            if self.path not in {"/api/workflows/status", "/api/workflows/delete"}:
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096 or self.headers.get("Content-Type") != "application/json":
                    raise ValueError("invalid_request")
                data = json.loads(self.rfile.read(length))
                expected = {"workflow_id", "version"}
                if self.path == "/api/workflows/status":
                    expected.add("enabled")
                if not isinstance(data, dict) or set(data) != expected:
                    raise ValueError("invalid_request")
                root = store.root_dir.parent / "workflows"
                if not (root / "index.sqlite").is_file():
                    raise ValueError("workflow_unavailable")
                storage = Storage(root)
                result = storage.delete(**data) if self.path == "/api/workflows/delete" else storage.set_enabled(**data)
            except (ValueError, TypeError):
                self.send_error(400)
                return
            except (OSError, sqlite3.Error):
                self.send_error(503)
                return
            changes.invalidate(tasks=True, detail=False)
            body = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            host = self.headers.get("Host", "")
            if host not in {
                f"127.0.0.1:{self.server.server_port}",
                f"localhost:{self.server.server_port}",
            }:
                self.send_error(403)
                return
            url = urlsplit(self.path)
            try:
                if url.path == "/":
                    body, mime = asset, "text/html; charset=utf-8"
                elif url.path in {"/api/tasks", "/api/trace"}:
                    query = parse_qs(url.query)
                    detail = url.path == "/api/trace"
                    trace_id = query.get("id", [""])[0]
                    limit = int(query["limit"][0]) if "limit" in query else None
                    if detail and not IDENTIFIER.fullmatch(trace_id):
                        raise ValueError("INVALID_TRACE_ID")
                    if limit is not None and not 1 <= limit <= 300:
                        raise ValueError("INVALID_TASK_LIMIT")
                    with read_lock:
                        # A dead or unavailable native watcher cannot validate cached data.
                        etag = None
                        emitters = watcher.emitters.copy()
                        if watcher.is_alive() and emitters and all(e.is_alive() for e in emitters):
                            version = changes.version(detail=detail)
                            living = [] if detail else store.living_workflow_processes()
                            key = (version, self.path, living)
                            etag = '"' + hashlib.sha256(repr(key).encode()).hexdigest() + '"'
                        if etag is not None and self.headers.get("If-None-Match") == etag:
                            self.send_response(304)
                            self.send_header("ETag", etag)
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            return
                        data = store.trace(trace_id) if detail else store.tasks(limit=limit)
                        body = json.dumps(data, ensure_ascii=False).encode()
                    mime = "application/json; charset=utf-8"
                else:
                    self.send_error(404)
                    return
            except ValueError:
                self.send_error(400)
                return
            except OSError:
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            if url.path != "/" and etag is not None:
                self.send_header("ETag", etag)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    class ObservationServer(ThreadingHTTPServer):
        def server_close(self):
            watcher.stop()
            if watcher.ident is not None:
                watcher.join()
            super().server_close()

    server = ObservationServer(("127.0.0.1", port), Handler)
    if not isinstance(watcher, PollingObserver):
        # Watch their shared parent so new directories and atomic replacements are covered.
        watch_root = store.root_dir.parent.resolve()
        while not watch_root.is_dir():
            watch_root = watch_root.parent
        try:
            watcher.schedule(changes, str(watch_root), recursive=True)
            watcher.start()
        except OSError:
            watcher.stop()
    return server


@contextmanager
def background_server(root_dir, *, port=DEFAULT_PORT):
    """Serve alongside the conversation and release the listener on every exit path."""
    with create_server(root_dir, port=port) as server:
        thread = threading.Thread(
            target=server.serve_forever,
            kwargs={"poll_interval": 0.1},
            name="karen-observation-server",
            daemon=True,
        )
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser(description=messages.OBSERVATION_CLI_DESCRIPTION)
    parser.add_argument("--root", type=Path, default=Path.home() / ".Karne" / "observability")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open", action="store_true", help=messages.OBSERVATION_OPEN_HELP)
    args = parser.parse_args()
    with create_server(args.root, port=args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(messages.OBSERVATION_URL.format(url=url), flush=True)
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
