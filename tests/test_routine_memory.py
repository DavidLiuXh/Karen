"""Verified routine scheduling may skip derivation without dropping history."""
from datetime import date, timedelta
from types import SimpleNamespace

import pytest
from dynamic_graph import RunResult

from karen import IntentSession, Karen
from karen.context import ContextMemory, DetailQuery, TimeRange
from karen.intent.recognizer import Message
from test_context import LocalEmbeddings, MemoryModel, event
from test_workflow import discover, request


async def test_raw_only_release_is_durable_and_scoped(tmp_path):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings())
    await service.start()
    a = event("GitHub Trending 日榜", request="scheduled")
    b = event("日榜已保存 /tmp/report.html", request="scheduled", kind="task_result")
    different_request = event("我住在北京", request="real-user")
    different_conversation = event("新的偏好", request="scheduled").model_copy(
        update={"conversation_id": "different"}
    )
    receipts = [service.submit(e, deferred=True) for e in
                (a, b, different_request, different_conversation)]
    service.finish_request(a.conversation_id, a.request_id, raw_only=True)
    await service.flush()
    try:
        for receipt in receipts[:2]:
            status = await service.write_status(receipt)
            assert (status.raw, status.derived, status.index, status.attempts) == (
                "persisted", "skipped", "indexed", 0
            )
            assert receipt.event_id not in service._trace_links
        for receipt in receipts[2:]:
            assert (await service.write_status(receipt)).derived == "held"
        assert not model.requests
    finally:
        await service.close()

    # Recovery and a later ordinary release must not re-extract skipped events.
    service = ContextMemory(root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        service.finish_request(a.conversation_id, a.request_id)
        await service.flush()
        assert not model.requests
        assert service.storage.load_event(b.event_id) == b
        details = await service.search_details(DetailQuery(
            text="report.html", request_id=a.request_id, conversation_id=a.conversation_id,
        ))
        assert details.status == "complete"
        assert any("/tmp/report.html" in hit.text for hit in details.hits)
        records = service.storage.collection(TimeRange(
            start=a.occurred_at - timedelta(minutes=1),
            end=b.occurred_at + timedelta(minutes=1),
        ), None, target="tasks")
        assert any(item["request_id"] == a.request_id for item in records["items"])
        service.finish_request(different_request.conversation_id, different_request.request_id)
        await service.flush()
        assert any(r.role == "memory_extract" for r in model.requests)
        assert (await service.write_status(receipts[2])).derived == "committed"
        assert (await service.write_status(receipts[3])).derived == "held"
        assert (await service.write_status(receipts[0])).derived == "skipped"
    finally:
        await service.close()


@pytest.mark.parametrize("case", [
    "reviewed", "unreviewed", "opt_out", "failed", "incomplete",
    "approval", "existing_exchange", "todo_capture",
])
async def test_bound_workflow_memory_policy_only_skips_successful_reviewed_routine(
    tmp_path, monkeypatch, case,
):
    workflows, engine, _, _, _ = await discover(tmp_path)
    workflow_id = workflows.storage.candidates("daily value")[0].workflow_id
    model = MemoryModel()
    memory = ContextMemory(root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings())
    await memory.start()
    agent = Karen(intent=None, engine=engine, memory=memory, workflows=workflows)
    monkeypatch.setattr("karen.agent.reviewed_daily_day",
                        lambda *_: None if case == "unreviewed" else date(2026, 10, 25))
    monkeypatch.setenv("KAREN_ROUTINE_WORKFLOW_MEMORY", "full" if case == "opt_out" else "raw_only")
    session = IntentSession(timezone="Asia/Shanghai", bound_workflow_id=workflow_id)
    if case == "existing_exchange":
        session = session.model_copy(update={"messages": (Message(role="user", content="新增偏好"),)})
    if case in {"failed", "incomplete", "approval"}:
        async def unsuccessful(*args, **kwargs):
            status = {"failed": "FAILED", "incomplete": "COMPLETED", "approval": "AWAITING_APPROVAL"}[case]
            return RunResult(run_id="fixture", execution_status=status, output_complete=False), ()
        monkeypatch.setattr(agent, "_run_goal", unsuccessful)
        monkeypatch.setattr(agent, "_record_workflow_outcome", lambda *args: None)
    try:
        turn = await agent.advance(session, "scheduled daily report",
                                   received_at=request(engine).received_at,
                                   capture_todo=case == "todo_capture")
        if turn.result.execution_status != "AWAITING_APPROVAL":
            agent.record_response(turn.session, "日榜交付结果")
        await memory.flush()
        rows = memory.storage.event_rows(request_id=turn.session.request_id)
        kinds = {row["event_type"] for row in rows}
        assert {"user_message", "goal_created"} <= kinds
        if case != "approval":
            assert {"task_result", "assistant_message"} <= kinds
        if case == "reviewed":
            assert model.requests == []
            assert all(memory.storage.job(row["event_id"])["derived"] == "skipped" for row in rows)
            assert turn.result.outputs["answer"] == "2026-10-25"
            raw_result = next(memory.storage.load_event(row["event_id"]) for row in rows
                              if row["event_type"] == "task_result")
            assert raw_result.payload["outputs"] == turn.result.outputs
            # A real user message after the routine remains eligible for learning.
            receipt = memory.submit(event("以后我住在北京", request="feedback"), deferred=True)
            memory.finish_request("conversation", "feedback")
            await memory.flush(receipt)
            assert (await memory.write_status(receipt)).derived == "committed"
        else:
            assert any(r.role == "memory_extract" for r in model.requests)
    finally:
        await memory.close()
        await workflows.close()
