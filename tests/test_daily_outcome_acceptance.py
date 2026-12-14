"""Source and delivery receipts must not be confused with visual acceptance."""

import json
from copy import deepcopy
from datetime import date, datetime, timezone
from hashlib import sha256
from types import SimpleNamespace

import pytest
from dynamic_graph import GoalSpec, RunResult

from karen.workflow import ReusableWorkflows
from karen.workflow.contracts import CompactOutcomeAcceptance, CriterionEvidence, Verification
from karen.workflow.daily_acceptance import (
    daily_source_review_evidence,
    fetch_commit_timestamp,
    plan_daily_review,
    reviewed_daily_renderer,
)
from karen.workflow.daily_proof import DAILY_URL, _compact_projection, _read_saved_digest


def goal_and_evidence(day="2026-12-13"):
    raw = """# Trending
See what the GitHub community is most excited about today.
## example / first
A public repository
Python 1,010 22 Built by 5 stars today
## example / second
Another public repository
Rust 100 3 Built by 10 stars today
You can’t perform that action at this time.
"""
    goal = GoalSpec(
        objective="Frozen synthetic daily report",
        inputs={"timezone": "Asia/Shanghai"},
        success_criteria=[{"id": k, "description": f"fixture {k}"}
                          for k in ("criterion_1", "criterion_2", "criterion_3",
                                    "nonempty_trending", "browser_launch")],
    )
    evidence = {"artifacts": [
        {"source_node": "fetch_trending", "capability": "deepseek.fetch@1.0.0",
         "input_references": {"url": {"literal": DAILY_URL}},
         "output": {"content": raw, "extracted_bytes": len(raw.encode()),
                    "url": DAILY_URL, "truncated": False}},
        {"source_node": "parse_trending", "output": {
            "source_url": DAILY_URL, "as_of_local": day + " (Asia/Shanghai)",
            "repos": [
                {"name": "example/first", "url": "https://github.com/example/first",
                 "language": "Python", "stars": "1010", "forks": "22", "stars_today": "5 stars today"},
                {"name": "example/second", "url": "https://github.com/example/second",
                 "language": "Rust", "stars": "100", "forks": "3", "stars_today": "+10"},
            ],
        }},
        {"source_node": "build_html", "output": {"html": {"readback": {"sha256": "fixture digest"}}}},
        {"source_node": "write_html", "output": {"path": "/tmp/report.html"}},
        {"source_node": "read_html", "output": {"links_verified": 2, "bytes_verified": 10}},
        {"source_node": "open_in_browser", "output": {"launch_requested": True}},
        {"source_node": "final_report", "output": {"answer": "fixture"}},
    ]}
    return goal, evidence


@pytest.mark.parametrize("case", ["ok", "weekly_sample", "missing_row", "new_rank", "wrong_counter",
                                  "wrong_link", "truncated", "no_footer", "wrong_day", "no_timestamp"])
def test_daily_source_verification_keeps_unobserved_properties_unknown(case):
    day = date(2026, 12, 14 if case == "weekly_sample" else 13)
    goal, evidence = goal_and_evidence(day.isoformat())
    stamp = datetime(2026, 12, day.day, 1, tzinfo=timezone.utc)
    fetched = evidence["artifacts"][0]["output"]
    parsed = evidence["artifacts"][1]["output"]
    if case == "missing_row":
        parsed["repos"].pop()
    elif case == "new_rank":
        parsed["repos"].reverse()
    elif case == "wrong_counter":
        parsed["repos"][0]["stars_today"] = "50"
    elif case == "wrong_link":
        parsed["repos"][0]["url"] = "https://github.com/example/second"
    elif case == "truncated":
        fetched["truncated"] = True
    elif case == "no_footer":
        raw = fetched["content"].rsplit("You can’t", 1)[0]
        fetched.update(content=raw, extracted_bytes=len(raw.encode()))
    elif case == "wrong_day":
        stamp = stamp.replace(day=12)
    elif case == "no_timestamp":
        stamp = None
    original = deepcopy(evidence)
    plan = plan_daily_review(goal, day, evidence, stamp)
    assert evidence == original
    statuses = {check.criterion_id: check.verdict for check in plan.checks}
    assert {statuses["criterion_2"], statuses["criterion_3"]} == {"unknown"}
    if case == "ok":
        assert plan.route == "deterministic" and not plan.pending_ids
        assert statuses["criterion_1"] == statuses["nonempty_trending"] == "supported"
    elif case == "weekly_sample":
        assert plan.route == "sampled_source_review" and plan.pending_ids == ("criterion_1",)
    else:
        assert plan.route == "source_review" and plan.pending_ids == ("criterion_1", "nonempty_trending")


def test_clock_is_bound_to_the_same_committed_artifact(tmp_path):
    result = SimpleNamespace(run_id="synthetic", artifacts=[
        {"node_id": "fetch_trending", "commit_state": "committed", "attempt": 1,
         "path": "artifacts/fetch_trending-1.json"},
    ])
    scope = {"run_id": "synthetic", "node_id": "fetch_trending", "phase": "execution"}
    events = [
        {**scope, "seq": 2, "event_type": "node_returned", "attempt": 1,
         "payload_ref": "artifacts/fetch_trending-1.json", "timestamp_utc": "2026-12-12T15:59:59+00:00"},
        {**scope, "seq": 3, "event_type": "state_committed", "timestamp_utc": "2026-12-12T16:00:01+00:00"},
    ]
    events_path = tmp_path / "events.jsonl"

    def write(rows):
        events_path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    write(events)
    assert fetch_commit_timestamp(tmp_path, result) == datetime(2026, 12, 12, 15, 59, 59, tzinfo=timezone.utc)
    write([{**events[0], "run_id": "different"}, events[1]])
    assert fetch_commit_timestamp(tmp_path, result) is None
    write([{**events[0], "payload_ref": "artifacts/fetch_trending-2.json"}, events[1]])
    assert fetch_commit_timestamp(tmp_path, result) is None
    write([events[0], events[1], {**events[1], "seq": 4}])
    assert fetch_commit_timestamp(tmp_path, result) is None


@pytest.mark.parametrize("mode", ["deterministic", "sample", "bad_reference", "guard_fallback", "disabled"])
async def test_background_routes_and_does_not_authorize_an_unobserved_render(tmp_path, monkeypatch, mode):
    sample = mode in {"sample", "bad_reference"}
    day = date(2026, 12, 14 if sample else 13)
    goal, compact = goal_and_evidence(day.isoformat())
    original = deepcopy(compact)
    original["artifacts"][2]["output"]["html"]["original"] = "full report not needed for source review"
    result = RunResult(run_id="1" * 32, execution_status="COMPLETED", output_complete=True)
    run_dir = tmp_path / "runs" / result.run_id
    run_dir.mkdir(parents=True)
    (run_dir / "goal.json").write_text(goal.model_dump_json())
    workflows = ReusableWorkflows(root_dir=tmp_path / "workflow", runs_dir=tmp_path / "runs", model=None)
    receipt = CriterionEvidence(criterion_id="browser_launch", verdict="supported",
                                reason="fixture", evidence=["/evidence/artifacts/5/output/launch_requested"])
    storage, calls = [], []
    monkeypatch.setattr(workflows.storage, "load", lambda *_: SimpleNamespace(
        workflow_id="fixture", proposal=SimpleNamespace(model_dump=lambda **_: {}),
    ))

    async def review(role, instruction, data, contract):
        scope = [item["id"] for item in data["goal"]["success_criteria"]]
        calls.append((scope, data["evidence"]))
        verdict = "supported" if sample and contract is CompactOutcomeAcceptance else "unknown"
        ref = "/evidence/artifacts/0/output/content" if mode != "bad_reference" else "/evidence/not-present"
        fields = {"criteria": [
            CriterionEvidence(criterion_id=key, verdict=verdict,
                              reason="fixture", evidence=[ref] if verdict == "supported" else [])
            for key in scope
        ]}
        if contract is CompactOutcomeAcceptance:
            fields["needs_full_evidence"] = False
        if contract is Verification:
            fields.update(generalizable=True, reason="fixture")
        return contract(**fields)

    async def project(*args, **kwargs):
        return None if mode == "guard_fallback" else compact

    monkeypatch.setattr(workflows, "_load_run", lambda _run: (SimpleNamespace(document=lambda: {}), original, {}))
    monkeypatch.setattr(workflows.storage, "outcome", lambda payload: storage.append(payload.copy()))
    monkeypatch.setattr(workflows, "_ask", review)
    monkeypatch.setattr("karen.workflow.service.browser_launch_acceptance", lambda *args: receipt)
    monkeypatch.setattr("karen.workflow.service.reviewed_daily_day", lambda *args: day)
    monkeypatch.setattr("karen.workflow.service.fetch_commit_timestamp", lambda *args: datetime(
        2026, 12, day.day, 1, tzinfo=timezone.utc))
    monkeypatch.setattr("karen.workflow.service.compact_daily_evidence", project)
    monkeypatch.setenv("KAREN_DAILY_DETERMINISTIC_ACCEPTANCE", "off" if mode == "disabled" else "on")
    await workflows._finish_outcome({"_result": result, "workflow_id": "fixture", "version": 1, "pause": False})
    assert storage[0]["business_acceptance"] == "unknown" and storage[0]["pause"] is False
    if mode == "deterministic":
        assert not calls
    elif sample:
        assert calls[0][0] == ["criterion_1"]
        assert calls[0][1] == daily_source_review_evidence(compact, calls[0][1]["daily_source_check"])
        assert "output" not in calls[0][1]["artifacts"][2]
        assert len(calls) == (2 if mode == "bad_reference" else 1)
        if mode == "bad_reference":
            assert calls[1][0] == ["criterion_1"]
            assert calls[1][1]["artifacts"] == original["artifacts"]
    else:
        assert len(calls) == 1
        assert set(calls[0][0]) == {"criterion_1", "criterion_2", "criterion_3", "nonempty_trending", "browser_launch"}
        assert calls[0][1] is original


async def test_renderer_probe_changes_when_the_template_does(monkeypatch):
    assert await reviewed_daily_renderer()

    async def different(*args):
        return {"html": "<html><body>Changed template</body></html>"}

    monkeypatch.setattr("karen.workflow.daily_acceptance.github_trending_renderer",
                        lambda: SimpleNamespace(handler=different))
    assert not await reviewed_daily_renderer()


NAME = "github-trending-2047-01-02.html"


def test_readback_same_length_mutation_and_no_symlink(tmp_path):
    p = tmp_path / NAME
    payload = "中文原文\r\n".encode()
    p.write_bytes(payload)
    assert _read_saved_digest(str(p), len(payload), root=tmp_path) == sha256(payload).hexdigest()
    altered = payload[:-2] + b"!!"
    p.write_bytes(altered)
    assert _read_saved_digest(str(p), len(payload), root=tmp_path) != sha256(payload).hexdigest()
    assert _read_saved_digest(str(p), len(payload) - 1, root=tmp_path) is None
    target = tmp_path / "replacement"
    p.rename(target)
    p.symlink_to(target)
    with pytest.raises(OSError):
        _read_saved_digest(str(p), len(payload), root=tmp_path)


def test_layout_and_excerpt_text_are_exactly_recoverable():
    html = "".join(f"编号{i:04d}" for i in range(1000))
    saved = {"preview": html[:2048], "tail": html[-1024:], "excerpts": [
        {"match": html[start:start + 8], "offset": start, "text": html[start - 100:start + 160]}
        for start in [300, 2100, 2200, 2300, len(html) - 500]
    ]}
    packed = _compact_projection(saved, html)
    assert packed["preview"] == saved["preview"]
    assert packed["tail"] == saved["tail"]
    for original, encoded in zip(saved["excerpts"], packed["excerpts"], strict=True):
        field, start, end = encoded["text_range"]
        if field.startswith("windows/"):
            value = packed["windows"][int(field.split("/")[1])]
        else:
            value = packed[field]
        assert value[start:end] == original["text"]
        assert (encoded["match"], encoded["offset"]) == (original["match"], original["offset"])
