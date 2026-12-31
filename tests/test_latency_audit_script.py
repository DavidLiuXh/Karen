"""Validate latency diagnostics against known dependency paths and receipt times."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sqlite3

spec = spec_from_file_location("audit_task_latency", Path(__file__).resolve().parents[1] / "scripts" / "audit_task_latency.py")
audit = module_from_spec(spec)
spec.loader.exec_module(audit)


def test_dependency_idle_gap():
    graph = {"nodes": [
        {"id": "a", "kind": "tool", "depends_on": []},
        {"id": "b", "kind": "tool", "depends_on": []},
        {"id": "c", "kind": "llm", "depends_on": ["a"]},
    ]}
    result = {"node_records": [
        {"node_id": "a", "started_after_seconds": 0, "ended_after_seconds": 2},
        {"node_id": "b", "started_after_seconds": 0, "ended_after_seconds": 8},
        {"node_id": "c", "started_after_seconds": 8, "ended_after_seconds": 18},
    ]}
    timing = audit.node_timing(result, graph)
    assert timing["node_wall_s"] == 18
    assert timing["dependency_only_lower_bound_s"] == 12
    assert timing["gap_upper_bound_s"] == 6
    assert timing["nodes"][2]["ready_wait_s"] == 6


def test_prior_input_wait_readonly(tmp_path):
    assert audit.prior_input_wait(tmp_path, "trace", "2026-12-31T02:00:10+00:00", 7) is None
    (tmp_path / "tasks").mkdir()
    path = tmp_path / "tasks" / "tasks.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE task_turns (trace_id TEXT, received_at TEXT)")
        db.execute("INSERT INTO task_turns VALUES (?, ?)", ("trace", "2026-12-31T02:00:00+00:00"))
    before = path.read_bytes()
    assert audit.prior_input_wait(tmp_path, "trace", "2026-12-31T02:00:10+00:00", 7) == 3
    assert audit.prior_input_wait(tmp_path, "trace", "2026-12-31T02:00:10+00:00", 11) is None
    assert path.read_bytes() == before
