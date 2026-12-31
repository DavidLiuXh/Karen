"""Read-only foreground latency audit. Never print raw prompts or response text."""
import argparse
from collections import defaultdict
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
from statistics import median


def read_events(path):
    try:
        return [json.loads(line) for line in path.read_text().splitlines()]
    except (OSError, ValueError):
        return []


def data(event):
    value = event.get("data", {})
    if isinstance(value, dict) and isinstance(value.get("preview"), dict):
        return value["preview"]
    return value if isinstance(value, dict) else {}


def node_timing(result, graph):
    """Dependency-only timing is a lower bound, not a promise of safe savings."""
    records = {
        row["node_id"]: row for row in result.get("node_records", [])
        if isinstance(row.get("started_after_seconds"), (float, int))
        and isinstance(row.get("ended_after_seconds"), (float, int))
    }
    nodes = {node["id"]: node for node in graph.get("nodes", [])}
    if not nodes or set(records) != set(nodes):
        return None
    durations = {k: row["ended_after_seconds"] - row["started_after_seconds"]
                 for k, row in records.items()}
    if any(v < 0 for v in durations.values()):
        return None
    finish = {}
    while len(finish) < len(nodes):
        previous_count = len(finish)
        for key, node in nodes.items():
            parents = node.get("depends_on", [])
            if key not in finish and all(p in finish for p in parents):
                finish[key] = max((finish[p] for p in parents), default=0) + durations[key]
        if len(finish) == previous_count:
            return None
    wall = max(r["ended_after_seconds"] for r in records.values()) - min(
        r["started_after_seconds"] for r in records.values()
    )
    rows = []
    for key, node in nodes.items():
        row = records[key]
        parents = node.get("depends_on", [])
        ready_wait = (max(0, row["started_after_seconds"] - max(
            records[parent]["ended_after_seconds"] for parent in parents
        )) if parents else None)
        rows.append({
            "node": key, "kind": node["kind"], "attempts": row.get("attempts"),
            "duration_s": round(durations[key], 3),
            "ready_wait_s": round(ready_wait, 3) if ready_wait is not None else None,
            "resource_wait_s": round(row.get("resource_wait_seconds", 0), 3),
        })
    return {
        "node_wall_s": round(wall, 3),
        "dependency_only_lower_bound_s": round(max(finish.values()), 3),
        "gap_upper_bound_s": round(max(0, wall - max(finish.values())), 3),
        "nodes": rows,
    }


def prior_input_wait(root, trace_id, finished_at, wall_seconds):
    """Time before the input span, including any routing/queue overhead."""
    if not trace_id or not finished_at:
        return None
    try:
        db = root / "tasks" / "tasks.sqlite3"
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            row = connection.execute(
                "SELECT received_at FROM task_turns WHERE trace_id=?", (trace_id,)
            ).fetchall()
        if len(row) != 1:
            return None
        received = datetime.fromisoformat(row[0][0])
        finished = datetime.fromisoformat(finished_at)
        delta = (finished - received).total_seconds() - wall_seconds
        return round(max(0, delta), 3) if delta >= -0.01 else None
    except (OSError, sqlite3.Error, ValueError, TypeError):
        return None


def audit(root, limit=30, since=None):
    traces = root / "observability" / "traces"
    totals = defaultdict(list)
    tasks = []
    for path in sorted(traces.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
        if since is not None and path.stat().st_mtime < since.timestamp():
            break
        events = read_events(path)
        root_event = next((e for e in reversed(events)
                           if e.get("event_type") == "span.finished" and e.get("stage") == "input"), None)
        if root_event is None:
            continue
        stages = defaultdict(list)
        for event in events:
            if event.get("event_type") != "span.finished" or event.get("duration_ms") is None:
                continue
            name = event.get("stage")
            if name == "model.call":
                name = "model:" + event.get("model_role", "unknown")
            seconds = event["duration_ms"] / 1000
            stages[name].append(round(seconds, 3))
            totals[name].append(seconds)
        execution = next((data(e) for e in events if e.get("event_type") == "execution.result"), {})
        run_id = execution.get("run_id")
        timing = None
        if isinstance(run_id, str) and re.fullmatch(r"[a-f0-9]{32}", run_id):
            folder = root / "runs" / run_id
            try:
                timing = node_timing(json.loads((folder / "result.json").read_text()),
                                     json.loads((folder / "graph.json").read_text()))
            except (OSError, ValueError, KeyError, TypeError):
                pass
        tasks.append({
            "task_id": root_event.get("task_id"),
            "trace": root_event.get("trace_id"), "finished_at_utc": root_event.get("timestamp_utc"),
            "outcome": data(root_event).get("outcome"), "wall_s": round(root_event["duration_ms"] / 1000, 3),
            # Individual spans may overlap: do not sum them to get end-to-end latency.
            "stage_spans_s": dict(stages), "node_latency": timing,
            "pre_input_s": prior_input_wait(root, root_event.get("trace_id"),
                                             root_event.get("timestamp_utc"),
                                             root_event["duration_ms"] / 1000),
        })
        if len(tasks) >= limit:
            break
    return {
        "task_count": len(tasks),
        "stages": {stage: {"count": len(values), "median_s": round(median(values), 3),
                           "max_s": round(max(values), 3)} for stage, values in sorted(totals.items())},
        "tasks": tasks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / ".Karne")
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--since", type=datetime.fromisoformat, default=None)
    args = parser.parse_args()
    if args.limit <= 0:
        parser.error("limit must be positive")
    if args.since and args.since.tzinfo is None:
        parser.error("since must include a timezone (e.g., 2026-12-25T00:00:00+08:00)")
    print(json.dumps(audit(args.root, args.limit, args.since), ensure_ascii=False, indent=2))
