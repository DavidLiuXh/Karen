"""Product-oriented offline replays; see docs/P0_REPLAY.md for scope and denominators."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from dynamic_graph import FakeModelClient, RunResult
from dynamic_graph.models.client import ModelCallError

from karen import IntentRecognizer, IntentSession, Karen, TaskTurn
from karen.intent.recognizer import ClarificationItem, Message
from karen.message import messages
from karen.observability import Observer
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore

SEED = "请整理 A 项目的季度材料"
OTHER = "请整理 B 项目的季度材料"
CLARIFICATION = "报告要 Markdown 还是 PDF？"
NOW = datetime(2026, 11, 30, 1, 30, tzinfo=UTC)
SOURCE = {"channel": "replay", "id": "input-1"}


@dataclass(frozen=True)
class Replay:
    id: str
    text: str
    expected: str
    reply: str | None = None
    state: str = "waiting"
    other: bool = False
    restart: bool = False
    focused: bool = False


CASES = (
    Replay("storage-new", "解释一下 CephFS 的目录分片。", "new", "new", restart=True),
    Replay("issue-new", "帮我总结编译器项目的开放 Issue。", "new", "new", restart=True),
    Replay("geometry-new", "给我设计一道圆切线练习。", "new", "new", other=True),
    Replay("travel-new", "比较周末去两座城市的车程。", "new", "new", other=True, focused=True),
    Replay("blank-slate-new", "统计这段示例数据里有多少记录。", "new", state="empty"),
    Replay("settled-new", "解释 Linux 的缺页异常。", "new", "new", state="completed", focused=True),
    Replay("format-held", "Markdown", "held", "continue", restart=True),
    Replay("changed-mind-held", "还是 PDF 吧", "held", "continue", other=True, restart=True),
    Replay("unclear-held", "就原来的", "held", "continue", other=True, focused=True),
    Replay("provider-timeout-held", "改成一页", "held", "timeout", restart=True),
    Replay("format-bound", "/reply {first} Markdown", "first", restart=True),
    Replay("short-active", "PDF", "first", focused=True),
    Replay("explicit-switch", "/reply {other} 我改主意了，用 Markdown", "other", other=True, restart=True),
    Replay("label-owner", "任务 {first} 改成一页", "first", other=True),
    Replay("focused-revision", "只保留报告的结论和出处。", "first", "continue",
           state="completed", focused=True),
    Replay("held-then-bound", "PDF", "resolve", "continue", other=True, restart=True),
    Replay("held-then-new", "比较两个开源工具的差异。", "release", "timeout", restart=True),
)

DELIVERIES = (
    ("report-complete", "COMPLETED", True, True),
    ("report-partial", "FAILED", False, True),
    ("file-not-committed", "FAILED", False, False),
)


class ReplayAgent:
    def __init__(self, reply):
        self.calls = []
        self.is_timeout = reply == "timeout"
        responses = [] if reply in {None, "timeout"} else [{
            "input_types": ["task_request" if reply == "new" else "task_control"],
            "handling": "assess",
            "task_relation": reply,
            "reason": "Frozen model decision; the test measures task orchestration only.",
        }]
        self.model = FakeModelClient(responses)
        self.intent = self if self.is_timeout else IntentRecognizer(self.model)

    async def classify(self, *args, **kwargs):
        raise ModelCallError("MODEL_UNAVAILABLE", "deterministic replay timeout", retryable=True)

    async def advance(self, session, text, *, received_at, **kwargs):
        self.calls.append((session, text, received_at))
        if session.completed:
            session = session.next_turn()
        session = session.model_copy(update={
            "messages": (*session.messages, Message(role="user", content=text)),
            "reference_time_utc": session.reference_time_utc or received_at,
        })
        if text in {SEED, OTHER}:
            question = ClarificationItem(
                question_id="format", text=CLARIFICATION, asked_after=1,
            )
            return TaskTurn(session.model_copy(update={"clarification_items": (question,)}))
        return TaskTurn(session.model_copy(update={"reply": "已整理，来源：https://example.org/source"}))


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.id)
async def test_p0_task_replay(tmp_path, case):
    store = TaskStore(tmp_path / "tasks")
    agent = ReplayAgent(case.reply)
    session = IntentSession(timezone="Asia/Shanghai")
    manager = TaskManager(agent, store=store)
    first = other = None
    try:
        if case.state != "empty":
            first = manager.submit(SEED if case.state == "waiting" else "请概述 A 项目一期结果", session)
        if case.other:
            other = manager.submit(OTHER, session)
        await manager.drain()
        if case.restart:
            await manager.close()
            store.close()
            store = TaskStore(tmp_path / "tasks")
            manager = TaskManager(agent, store=store)
            assert manager.tasks[first.task_id].state == "waiting"
            assert manager.tasks[first.task_id].session is None
        ui = TaskInteraction(manager, session)
        if case.focused:
            ui.focus = first.task_id
        known = set(manager.tasks)
        saved_calls = len(agent.calls)
        text = case.text.format(first=first.task_id if first else "", other=other.task_id if other else "")
        notice = await ui.accept_input(text, received_at=NOW, source=SOURCE)
        if case.expected in {"held", "resolve", "release"}:
            assert notice == messages.TASK_SELECT_OWNER
            assert ui.pending == (text, NOW, SOURCE)
            assert set(manager.tasks) == known and len(agent.calls) == saved_calls
            if case.expected == "held":
                assert all(task.state == "waiting" for task in manager.tasks.values())
                return
            command = f"/use {other.task_id}" if case.expected == "resolve" else "/new"
            notice = await ui.accept_input(command)
            assert ui.pending is None
        expected_owner = (
            first.task_id if case.expected == "first"
            else other.task_id if case.expected in {"other", "resolve"} else None
        )
        result_id = ui.submitted_task_id
        assert result_id and notice == messages.TASK_ACCEPTED.format(task_id=result_id)
        assert ui.submitted_source == SOURCE
        assert ui.pending is None
        await manager.drain()
        assert len(agent.calls) == saved_calls + 1
        submitted, result_text, timestamp = agent.calls[-1]
        assert timestamp == NOW
        expected_text = text.split(maxsplit=2)[2] if text.startswith("/reply ") else text
        assert expected_text == result_text
        if expected_owner:
            assert result_id == expected_owner and set(manager.tasks) == known
            if case.state == "waiting":
                assert submitted.questions == (CLARIFICATION,)
        else:
            assert result_id not in known and set(manager.tasks) == known | {result_id}
            assert not submitted.messages and not submitted.questions
        assert manager.tasks[result_id].state == "completed"
        assert "https://example.org/source" in manager.history(result_id)
        for existing_id in known - {result_id}:
            assert manager.tasks[existing_id].state == case.state
            assert manager.tasks[existing_id].turn_count == 1
    finally:
        await manager.close()
        store.close()


@pytest.mark.parametrize(
    "name,status,complete,committed",
    DELIVERIES,
    ids=[entry[0] for entry in DELIVERIES],
)
async def test_p0_delivery_replay(tmp_path, name, status, complete, committed):
    task_home = tmp_path / name
    with TemporaryDirectory(dir="/tmp") as transient:
        artifact = Path(transient).resolve() / "report.md"
        content = "Source: https://example.org/source\n"
        artifact.write_text(content)
        receipt = tmp_path / "run" / "artifacts" / "write-1.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(json.dumps({
            "source_node": "write",
            "capability": "file.write_text@1.0.0",
            "output": {"path": str(artifact), "bytes_written": len(content)},
        }))
        result = RunResult(
            run_id=name, execution_status=status, output_complete=complete,
            outputs={"answer": content, "files": [str(artifact)]},
            artifacts=[{
                "path": str(receipt), "node_id": "write",
                "commit_state": "committed" if committed else "uncommitted",
            }],
            recording={"status": "complete", "path": str(receipt.parent.parent)},
        )
        store = TaskStore(task_home)
        presenter = Karen(intent=None, engine=None, observer=Observer(), snapshot_deliveries=store.snapshot)

        class FileReplayAgent:
            async def advance(self, session, text, *, task_id, turn_id, **kwargs):
                deliveries = presenter._execution_result(result, task_id, turn_id)
                return TaskTurn(session, result, deliverables=deliveries)

        manager = TaskManager(FileReplayAgent(), store=store)
        try:
            task = manager.submit("请把公开资料整理成可交付的报告", IntentSession())
            await manager.drain()
            event = manager.events.get_nowait()
            assert event.state == ("completed" if complete else "failed")
            files = [entry for entry in event.deliverables if entry["kind"] == "file"]
            assert [item["available"] for item in files] == [committed]
        finally:
            await manager.close()
            store.close()

    store = TaskStore(task_home)
    try:
        manager = TaskManager(None, store=store)
        assert manager.tasks[task.task_id].state == ("completed" if complete else "failed")
        history = manager.history(task.task_id)
        assert "https://example.org/source" in history
        if committed:
            snapshot = store.files / files[0]["relative_path"]
            assert str(snapshot) in history and snapshot.read_text() == content
        else:
            assert messages.TASK_DELIVERY_MISSING.format(name="report.md") in history
    finally:
        await manager.close()
        store.close()
