"""Behavioral memory tests use source-bearing responses, never a real home directory."""

import asyncio
import time
from datetime import datetime, timedelta, timezone

import pytest
from dynamic_graph.models.client import ModelCallError, ModelResponse
from intent_helpers import ClarityAwareModel as FakeModelClient
from intent_helpers import TaskIntentModel
from langchain_core.embeddings import Embeddings

from karen.context import (
    ContextEvent,
    ContextMemory,
    DetailQuery,
    MemoryFlushError,
    MemoryQueueFull,
    PersistenceError,
    RecallQuery,
    TimeRange,
)
from karen.context.contracts import Evidence
from karen.context.storage import Storage, encode

UTC = timezone.utc


class LocalEmbeddings(Embeddings):
    model = "deterministic-test-v1"
    fail = False

    def embed_documents(self, texts):
        if self.fail:
            raise OSError("embedding offline")
        return [[1.0, float("上海" in text), float("北京" in text), 0.25] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


class MemoryModel:
    def __init__(self):
        self.requests = []
        self.fail_rank = False
        self.fail_extract = False
        self.slow_extract = None
        self.dependency = "none"
        self.requires_task_selection = False
        self.history_status = "none"
        self.kind = "relevance"
        self.collection_target = "interactions"
        self.task_status = None
        self.time_mode = "current"
        self.at = None
        self.time_range = None
        self.fact_key = "profile.residence.city"

    def extract_event(self, event):
        text = event["payload"].get("content", "")
        if not text:
            return {"facts": [], "summaries": []}
        evidence = [
            {"event_id": event["event_id"], "pointer": "/payload/content", "quote": text}
        ]
        city = "上海" if "上海" in text else "北京" if "北京" in text else None
        facts = []
        if city:
            facts.append({
                "candidate_id": "city",
                "fact_key": self.fact_key,
                "value": city,
                "text": text,
                "evidence": evidence,
            })
        return {
            "facts": facts,
            "summaries": [{"text": text, "event_kind": "statement", "evidence": evidence}],
        }

    async def generate(self, request):
        self.requests.append(request)
        data = request.input_data
        if request.role == "memory_extract":
            if self.slow_extract:
                await self.slow_extract.wait()
            if self.fail_extract:
                raise ModelCallError("TEST_AUTH_FAILED", "secret", retryable=False)
            if "new_event_ids" in data:
                return ModelResponse({"events": [
                    {"event_id": item["event_id"], **self.extract_event(item)}
                    for item in data["events"] if item["event_id"] in data["new_event_ids"]
                ]})
            item = next(e for e in data["events"] if e["event_id"] == data["new_event_id"])
            return ModelResponse(self.extract_event(item))
        if request.role == "memory_verify":
            decisions = []
            for fact in data["candidates"]:
                old = [m for m in data["existing"] if m["state"] == "active"]
                operation = (
                    "new"
                    if not old
                    else "reinforce"
                    if old[0]["value"] == fact["value"]
                    else "correct"
                    if "纠正" in fact["text"]
                    else "replace"
                    if "搬" in fact["text"]
                    else "conflict"
                )
                decisions.append(
                    {
                        "candidate_id": fact["candidate_id"],
                        "verification": "supported",
                        "operation": operation,
                        "matched_ids": [m["memory_id"] for m in old],
                        "reason": "direct captured evidence",
                    }
                )
            return ModelResponse({"decisions": decisions})
        if request.role == "memory_query":
            result = {
                "search_text": data["text"],
                "dialogue_dependency": self.dependency,
                "requires_task_selection": self.requires_task_selection,
                "kind": self.kind,
                "collection_target": self.collection_target,
                "task_status": self.task_status,
                "time_mode": self.time_mode,
                "needed_fact_keys": ["profile.residence.city"] if "住" in data["text"] else [],
            }
            if self.at:
                result["at"] = self.at.isoformat()
            if self.time_range:
                result["time_range"] = self.time_range.model_dump(mode="json")
            return ModelResponse(result)
        if request.role == "memory_rerank":
            if self.fail_rank:
                raise ModelCallError("RERANK_OFFLINE", "secret")
            anchors = data["history_candidates"]
            selected = anchors[:2] if self.history_status == "selected" else []
            return ModelResponse(
                {
                    "ranking": [
                        {"memory_id": mid, "relevance": "relevant", "reason": "test"}
                        for mid in data["primary_ids"]
                    ],
                    "history_status": self.history_status,
                    "selected_event_ids": [e["event_id"] for e in selected],
                    "related_request_ids": list(dict.fromkeys(e["request_id"] for e in selected)),
                    "history_reason": "resolved source" if selected else "test",
                }
            )
        raise AssertionError(request.role)


@pytest.fixture
async def memory(tmp_path):
    model = MemoryModel()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    yield service, model
    await service.close()


def event(
    text, *, request="task-1", kind="user_message", occurred_at=None, timezone="Asia/Shanghai"
):
    return ContextEvent(
        conversation_id="conversation",
        request_id=request,
        event_type=kind,
        timezone=timezone,
        payload={"content": text},
        **({"occurred_at": occurred_at} if occurred_at else {}),
    )


def query(text):
    return RecallQuery(
        text=text, conversation_id="conversation", request_id="new-task", timezone="Asia/Shanghai"
    )


async def test_future_move_plan_is_indexed_without_replacing_current_residence(tmp_path):
    class PlannedMoveModel(MemoryModel):
        async def generate(self, request):
            if request.role == "memory_extract":
                response = await super().generate(request)
                if response.payload["facts"] and "下个月" in response.payload["facts"][0]["text"]:
                    fact = response.payload["facts"][0]
                    fact["fact_key"] = "profile.residence.move_plan"
                    fact["value"] = {
                        "city": "上海",
                        "planned_for": {
                            "value": "2026-11",
                            "precision": "month",
                            "timezone": "Asia/Shanghai",
                            "origin": "inferred",
                        },
                        "status": "planned",
                    }
                return response
            if request.role == "memory_verify":
                candidate = request.input_data["candidates"][0]
                if candidate["fact_key"] == "profile.residence.move_plan":
                    return ModelResponse(
                        {
                            "decisions": [
                                {
                                    "candidate_id": candidate["candidate_id"],
                                    "verification": "supported",
                                    "operation": "new",
                                    "matched_ids": [],
                                    "reason": "未来计划与当前住所是不同事实",
                                }
                            ]
                        }
                    )
            return await super().generate(request)

    service = ContextMemory(
        root_dir=tmp_path / "context", model=PlannedMoveModel(), embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        current = event(
            "我目前住在北京。",
            request="current-residence",
            occurred_at=datetime(2026, 10, 4, tzinfo=UTC),
        )
        await service.flush(service.submit(current))
        planned = event(
            "我下个月会搬到上海。",
            request="move-plan",
            occurred_at=datetime(2026, 10, 4, 10, tzinfo=UTC),
        )
        receipt = service.submit(planned)
        await service.flush(receipt)
        _, stored, vectors = service.storage.snapshot()
        facts = {m.fact_key: m for m in stored.values() if m.layer == "m1"}
        residence, plan = facts["profile.residence.city"], facts["profile.residence.move_plan"]
        assert (
            residence.value == "北京" and residence.state == "active" and residence.valid_to is None
        )
        assert plan.value["city"] == "上海" and plan.value["status"] == "planned"
        assert plan.value["planned_for"]["value"] == "2026-11"
        assert plan.supersedes == [] and plan.corrects == [] and plan.state == "active"
        assert residence.memory_id in vectors and plan.memory_id in vectors
        assert (
            service.storage.load_event(planned.event_id).payload["content"]
            == planned.payload["content"]
        )
    finally:
        await service.close()


async def test_submit_is_isolated_nonblocking_and_close_persists_without_model(memory):
    service, model = memory
    model.slow_extract = asyncio.Event()
    original = event("一条原始消息")
    started = time.monotonic()
    receipt = service.submit(original)
    original.payload["content"] = "外部修改"
    assert time.monotonic() - started < 0.05
    await asyncio.wait_for(service.close(), 2)
    assert service.storage.load_event(receipt.event_id).payload["content"] == "一条原始消息"
    assert service.storage.job(receipt.event_id)["derived"] in {"pending", "extracting"}
    recovered = ContextMemory(
        root_dir=service.root_dir, model=MemoryModel(), embeddings=LocalEmbeddings()
    )
    await recovered.start()
    await asyncio.wait_for(recovered.flush(), 3)
    assert (await recovered.write_status(receipt)).index == "indexed"
    await recovered.close()


async def test_request_batch_survives_restart_and_preserves_event_evidence(memory):
    service, model = memory
    first = service.submit(event("我长期住在北京"), deferred=True)
    second = service.submit(event("你刚才提到了北京", kind="assistant_message"), deferred=True)
    other = service.submit(event("另一项任务", request="other"), deferred=True)
    await service.flush()
    assert (await service.write_status(first)).derived == "held"
    assert service.storage.load_event(first.event_id).payload["content"] == "我长期住在北京"
    assert not model.requests
    await service.close()

    recovered = ContextMemory(
        root_dir=service.root_dir, model=model, embeddings=LocalEmbeddings()
    )
    await recovered.start()
    try:
        assert (await recovered.write_status(second)).derived == "held"
        recovered.finish_request("conversation", "task-1")
        await recovered.flush()
        extracts = [r.input_data for r in model.requests if r.role == "memory_extract"]
        assert [r["new_event_ids"] for r in extracts] == [[first.event_id, second.event_id]]
        assert (await recovered.write_status(other)).derived == "held"
        _, memories, _ = recovered.storage.snapshot()
        m1 = [m for m in memories.values() if m.layer == "m1"]
        assert len(m1) == 1 and m1[0].value == "北京"
        assert {source.event_id for source in m1[0].sources} == {first.event_id}
        assert {m.sources[0].event_id for m in memories.values() if m.layer == "m2"} == {
            first.event_id, second.event_id,
        }
    finally:
        await recovered.close()


async def test_invalid_batch_output_falls_back_to_event_extraction(memory, monkeypatch):
    service, model = memory
    original = model.generate
    batch_calls = 0

    async def generate(request):
        nonlocal batch_calls
        if request.role == "memory_extract" and "new_event_ids" in request.input_data:
            batch_calls += 1
            return ModelResponse({"events": []})
        return await original(request)

    monkeypatch.setattr(model, "generate", generate)
    first = service.submit(event("我长期住在北京"), deferred=True)
    second = service.submit(event("已经记录", kind="assistant_message"), deferred=True)
    service.finish_request("conversation", "task-1")
    await service.flush()
    assert batch_calls == 2
    extracts = [r.input_data["new_event_id"] for r in model.requests if r.role == "memory_extract"]
    assert extracts == [first.event_id, second.event_id]
    assert (await service.write_status(first)).index == "indexed"
    assert (await service.write_status(second)).index == "indexed"


async def test_full_fact_extraction_change_recall_and_exact_source_lookup(memory):
    service, model = memory
    first = service.submit(event("我长期住在北京"))
    await service.flush(first)
    second = service.submit(event("我已经从北京搬到上海了", request="task-2"))
    await service.flush(second)
    result = await service.recall(query("我现在住在哪里"))
    assert result.status == "ok"
    active = [h.memory for h in result.m1 if not h.evidence_only]
    assert [m.value for m in active] == ["上海"]
    old = next(h for h in result.m1 if h.memory.value == "北京")
    assert old.evidence_only and old.memory.state == "superseded"
    assert active[0].supersedes == [old.memory.memory_id]
    assert any(h.memory.related_memory_ids for h in result.m2)
    detail = await service.search_details(DetailQuery(text="", sources=active[0].sources))
    assert detail.status == "complete"
    assert detail.hits[0].text == "我已经从北京搬到上海了"
    assert detail.hits[0].source.source_role == "user"
    assert all("memory" not in r.input_data for r in model.requests if r.role == "memory_query")
    assert len(encode(result.context()).encode()) <= 12 * 1024


async def test_new_fact_slot_collision_provides_existing_evidence_for_atomic_repair(tmp_path):
    class Model(MemoryModel):
        async def generate(self, request):
            if request.role != "memory_verify":
                return await super().generate(request)
            self.requests.append(request)
            data = request.input_data
            existing = data["existing"]
            if existing and "validation_error" in data:
                feedback = data["validation_error"]
                assert feedback["code"] == "EXISTING_FACT_NOT_MATCHED"
                assert feedback["candidate_id"] == "city"
                matched = feedback["matching_facts"]
                assert [(m["fact_key"], m["value"], m["state"]) for m in matched] == [
                    (self.fact_key, "北京", "active")
                ]
                assert matched[0]["memory_id"] == existing[0]["memory_id"]
                operation, matched_ids = "replace", [matched[0]["memory_id"]]
            else:
                operation, matched_ids = "new", []
            return ModelResponse({"decisions": [{
                "candidate_id": "city", "verification": "supported",
                "operation": operation, "matched_ids": matched_ids,
                "reason": "依据原文核对同一居住地槽位",
            }]})

    model = Model()
    service = ContextMemory(root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        await service.flush(service.submit(event("我住在北京")))
        receipt = service.submit(event("我搬到上海"))
        await service.flush(receipt)
        _, stored, _ = service.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert {m.value for m in facts if m.state == "active"} == {"上海"}
        assert {m.value for m in facts if m.state == "superseded"} == {"北京"}
        assert any(m.layer == "m2" and m.sources[0].event_id == receipt.event_id
                   for m in stored.values())
        repaired = [r for r in model.requests if "validation_error" in r.input_data]
        assert len(repaired) == 1
    finally:
        await service.close()


async def test_reinforcement_uses_unique_direct_sources_not_assistant_echoes(memory):
    service, _ = memory
    receipts = [service.submit(event("我住在北京", request=f"task-{i}")) for i in range(2)]
    for receipt in receipts:
        await service.flush(receipt)
    echo = service.submit(event("你住在北京", kind="assistant_message", request="task-3"))
    await service.flush(echo)
    _, memories, _ = service.storage.snapshot()
    facts = [m for m in memories.values() if m.layer == "m1"]
    assert len(facts) == 1 and len(facts[0].sources) == 2
    assert all(s.source_role == "user" for s in facts[0].sources)


@pytest.mark.parametrize(
    "text,state", [("纠正：我住在上海", "corrected"), ("我住在上海", "conflicted")]
)
async def test_correction_and_unexplained_conflict_preserve_versions(memory, text, state):
    service, _ = memory
    first = service.submit(event("我住在北京"))
    await service.flush(first)
    second = service.submit(event(text, request="task-2"))
    await service.flush(second)
    result = await service.recall(query("我住哪里"))
    old = next(h.memory for h in result.m1 if h.memory.value == "北京")
    new = next(h.memory for h in result.m1 if h.memory.value == "上海")
    assert old.state == state
    if state == "conflicted":
        assert old.conflict_group_id == new.conflict_group_id
        assert all(h.evidence_only for h in result.m1)
    else:
        assert new.corrects == [old.memory_id]


async def test_known_at_does_not_leak_later_state_or_reinforcement(memory):
    service, model = memory
    first = service.submit(event("我住在北京"))
    await service.flush(first)
    as_of = datetime.now(UTC)
    await asyncio.sleep(0.01)
    second = service.submit(event("我搬到上海", request="task-2"))
    await service.flush(second)
    model.time_mode, model.at = "known_at", as_of
    result = await service.recall(query("当时你认为我住在哪里"))
    assert {h.memory.value for h in result.m1} == {"北京"}
    assert result.m1[0].memory.state == "active"
    assert result.query_time_basis["mode"] == "known_at"


async def test_rerank_failure_retains_fusion_order_and_marks_unverified(memory):
    service, model = memory
    receipt = service.submit(event("我长期住在北京"))
    await service.flush(receipt)
    model.fail_rank = True
    result = await service.recall(query("我住在哪里"))
    assert result.status == "degraded"
    assert "RERANK_FAILED_FUSION_ORDER" in result.degradations
    assert result.m1 and all(
        h.relevance == "unverified" and h.rerank_rank is None for h in result.m1
    )
    no_answer = await service.recall(query("太阳表面温度是多少"))
    assert all(h.relevance == "unverified" for h in [*no_answer.m1, *no_answer.m2])
    assert no_answer.history.status != "selected"


async def test_embedding_failure_keeps_metadata_bm25_and_reports_index_failure(memory):
    service, model = memory
    service.embeddings.fail = True
    receipt = service.submit(event("我长期住在北京"))
    # Finite retry behavior is observed without waiting real backoff intervals.
    for _ in range(3):
        for _ in range(100):
            status = await service.write_status(receipt)
            if status.attempts:
                break
            await asyncio.sleep(0.01)
        service.storage.update_job(receipt.event_id, next_attempt_at=0)
        previous = status.attempts
        for _ in range(100):
            if (
                await service.write_status(receipt)
            ).attempts > previous or status.index == "failed":
                break
            await asyncio.sleep(0.01)
    with pytest.raises(MemoryFlushError):
        await asyncio.wait_for(service.flush(receipt), 2)
    result = await service.recall(query("我长期住在北京吗"))
    assert result.m1 and "VECTOR_RECALL_UNAVAILABLE" in result.degradations
    assert (await service.write_status(receipt)).raw == "persisted"


async def test_failed_extraction_does_not_block_following_job(memory):
    service, model = memory
    model.fail_extract = True
    failed = service.submit(event("坏事件"))
    with pytest.raises(MemoryFlushError):
        await asyncio.wait_for(service.flush(failed), 2)
    model.fail_extract = False
    good = service.submit(event("我住在北京", request="task-2"))
    await asyncio.wait_for(service.flush(good), 2)
    assert (await service.write_status(good)).index == "indexed"
    assert (await service.write_status(failed)).error_code == "TEST_AUTH_FAILED"


async def test_foreground_blocks_new_background_calls_but_raw_records_persist(memory):
    service, model = memory
    async with service.foreground():
        receipt = service.submit(event("我住在北京"))
        for _ in range(100):
            if (await service.write_status(receipt)).raw == "persisted":
                break
            await asyncio.sleep(0.005)
        assert (await service.write_status(receipt)).raw == "persisted"
        assert model.requests == []
        with pytest.raises(RuntimeError, match="FOREGROUND"):
            await service.flush()
    await service.flush(receipt)


async def test_related_pending_events_are_selected_and_unrelated_history_is_absent(memory):
    service, model = memory
    async with service.foreground():
        service.submit(event("生成 /tmp/report.html", request="old-task"))
        independent = await service.recall(query("写一首诗"))
        assert independent.history.messages == []
        assert not any(r.role == "memory_rerank" for r in model.requests)
        model.dependency, model.history_status = "needed", "selected"
        related = await service.recall(query("把刚才那个页面换成蓝色"))
        assert related.history.status == "selected"
        assert "/tmp/report.html" in related.history.messages[0]["content"]
        query_calls = [r for r in model.requests if r.role == "memory_query"]
        assert all("report.html" not in encode(r.input_data) for r in query_calls)
        model.history_status = "ambiguous"
        ambiguous = await service.recall(query("再打开那个页面"))
        assert ambiguous.history.status == "ambiguous" and ambiguous.history.messages == []


async def test_current_clarification_does_not_reload_its_own_summary_as_history(memory):
    service, model = memory
    await service.flush(service.submit(event("整理公园路线清单", request="current-task")))
    model.dependency = "current_task"
    result = await service.recall(
        query("主要是骑行路线").model_copy(
            update={
                "request_id": "current-task",
                "current_task_messages": [
                    {"role": "user", "content": "整理公园路线清单"},
                    {"role": "assistant", "content": "哪一类路线？"},
                ],
            }
        )
    )
    assert result.status == "empty" and result.history.status == "none"
    assert not result.m2 and not result.related_request_ids
    assert result.coverage["dialogue_dependency"] == "current_task"
    assert not result.coverage["requires_history"]
    assert not any(r.role == "memory_rerank" for r in model.requests)


async def test_external_history_anchors_exclude_sources_from_current_task(memory):
    service, model = memory
    await service.flush(service.submit(event("我住在北京", request="current-task")))
    await service.flush(service.submit(event("我住在北京", request="old-task")))
    model.dependency, model.history_status = "needed", "selected"
    result = await service.recall(
        query("沿用之前北京方案中的参数").model_copy(
            update={
                "request_id": "current-task",
                "current_task_messages": [{"role": "user", "content": "请沿用旧方案"}],
            }
        )
    )
    assert result.history.status == "selected"
    assert result.related_request_ids == ["old-task"]
    assert all(m["request_id"] != "current-task" for m in result.history.messages)
    rank_request = next(r for r in model.requests if r.role == "memory_rerank")
    assert "候选不足以唯一关联" in rank_request.task_instruction
    assert all(
        e["request_id"] != "current-task" for e in rank_request.input_data["history_candidates"]
    )


async def test_missing_external_history_still_clarifies_during_current_task(memory):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, ModelBindings
    from test_input_routing import clarify, routing

    from karen import IntentRecognizer, IntentSession, Karen

    service, backend = memory
    intent_model = FakeModelClient(
        [routing(), clarify("格式有要求吗？"), routing(types=["task_control"], relation="continue")]
    )
    executor = FakeModelClient()
    agent = Karen(
        intent=IntentRecognizer(intent_model),
        engine=DynamicGraphEngine(
            config=EngineConfig(runs_dir=service.root_dir / "runs"),
            models=ModelBindings(executor, executor),
        ),
        memory=service,
    )
    async with service.foreground():
        first = await agent.advance(IntentSession(timezone="Asia/Shanghai"), "帮我整理一份报告")
        backend.dependency, backend.history_status = "needed", "unavailable"
        backend.requires_task_selection = True
        second = await agent.advance(first.session, "沿用上周那份报告的格式")
    assert second.session.request_id == first.session.request_id
    assert second.result is None and second.memory_result.coverage["requires_history"]
    assert "哪一次任务" in second.session.questions[0]
    assert [r.role for r in intent_model.requests] == [
        "intent_router",
        "intent_clarity",
        "intent",
        "intent_router",
    ]
    assert not executor.requests


@pytest.mark.parametrize("requires_task_selection", [False, True])
async def test_failed_rerank_preserves_facts_but_does_not_authorize_old_task_continuation(
    memory, requires_task_selection,
):
    from test_input_routing import reply, routing

    from karen import IntentRecognizer, IntentSession

    service, backend = memory
    await service.flush(service.submit(event("我住在北京。", request="old-task")))
    backend.dependency = "needed"
    backend.requires_task_selection = requires_task_selection
    backend.kind = "detail"
    backend.fail_rank = True
    text = "继续之前那次任务，沿用北京住所。" if requires_task_selection else "我之前说住在哪里？"
    recalled = await service.recall(query(text))
    assert recalled.m1 or recalled.m2 or recalled.details
    assert "RERANK_FAILED_FUSION_ORDER" in recalled.degradations
    assert recalled.history.status == "unavailable"
    assert recalled.coverage["requires_history"] is requires_task_selection
    model = FakeModelClient([routing("assess" if requires_task_selection else "respond",
                                     types=["task_request"] if requires_task_selection else ["question"]),
                             reply("你之前说住在北京。")])
    result = await IntentRecognizer(model).advance(
        IntentSession(), text, memory_context=recalled.context(),
    )
    if requires_task_selection:
        assert result.questions and result.reply is None and result.goal is None
        assert not any(r.role == "intent_response" for r in model.requests)
    else:
        assert result.reply == "你之前说住在北京。" and not result.questions
        assert not recalled.related_request_ids and not recalled.history.messages


async def test_details_require_scope_decode_unicode_and_preserve_field_pointer(memory):
    service, _ = memory
    receipt = service.submit(event("参数是中文路径 /tmp/报告.html"))
    await service.flush(receipt)
    assert (await service.search_details(DetailQuery(text="报告"))).status == "needs_scope"
    result = await service.search_details(DetailQuery(text="报告", request_id="task-1"))
    assert result.status == "complete" and result.hits
    assert result.hits[0].source.pointer == "/payload/content"
    assert result.hits[0].source.sequence == receipt.sequence
    assert result.hits[0].request_id == "task-1"
    assert "/tmp/报告.html" in result.hits[0].text
    with pytest.raises(ValueError, match="SOURCE_QUOTE"):
        service.storage.source(
            Evidence(event_id=receipt.event_id, pointer="/payload/content", quote="fabricated"),
            {receipt.event_id: service.storage.load_event(receipt.event_id)},
        )


async def test_duplicate_ids_redaction_queue_limit_and_role_cannot_be_spoofed(memory):
    service, _ = memory
    original = event("password=secret-value")
    async with service.foreground():
        receipt = service.submit(original)
        assert service.submit(original) == receipt
        with pytest.raises(ValueError, match="MISMATCH"):
            service.submit(original.model_copy(update={"payload": {"content": "different"}}))
        await service._queue.join()
        stored = service.storage.load_event(receipt.event_id)
        assert "secret-value" not in encode(stored.model_dump(mode="json"))
        service._pending_bytes = 8 * 1024 * 1024
        with pytest.raises(MemoryQueueFull):
            service.submit(event("overflow"))
        service._pending_bytes = 0


async def test_second_writer_is_rejected_and_lock_released_on_close(memory):
    service, _ = memory
    second = ContextMemory(
        root_dir=service.root_dir, model=MemoryModel(), embeddings=LocalEmbeddings()
    )
    with pytest.raises(BlockingIOError):
        await second.start()
    await service.close()
    await second.start()
    await second.close()


def test_recovery_after_fsync_before_registration_and_incomplete_tail(tmp_path, monkeypatch):
    storage = Storage(tmp_path)
    storage.initialize()
    record = event("recover me")
    actual = storage._register
    monkeypatch.setattr(storage, "_register", lambda *args: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        storage.append(record, 1, datetime.now(UTC))
    path = next((tmp_path / "m3").glob("*.jsonl"))
    with path.open("ab") as stream:
        stream.write(b'{"partial":')
    monkeypatch.setattr(storage, "_register", actual)
    storage.recover()
    assert storage.load_event(record.event_id) == record
    assert storage.job(record.event_id)["derived"] == "pending"
    assert path.read_bytes().endswith(b"\n")


def test_malformed_middle_frame_is_not_silently_discarded(tmp_path):
    storage = Storage(tmp_path)
    storage.initialize()
    (tmp_path / "m3" / "2026-10-03.jsonl").write_text('{"broken":\n')
    with pytest.raises(PersistenceError, match="RECOVERY_CORRUPT"):
        storage.recover()


async def test_rotation_uses_source_timezone_and_attachment_read_is_bounded(memory):
    service, _ = memory
    async with service.foreground():
        receipt = service.submit(
            event("长原文" * 20000, occurred_at=datetime(2026, 10, 2, 16, 30, tzinfo=UTC))
        )
        await service._queue.join()
        assert (service.root_dir / "m3" / "2026-10-03.jsonl").exists()
        assert list((service.root_dir / "attachments").glob("*.json"))
        with pytest.raises(PersistenceError, match="BUDGET"):
            service.storage.load_event(receipt.event_id, max_bytes=1000)
        assert service.storage.load_event(receipt.event_id).payload["content"] == "长原文" * 20000


async def test_collection_counts_all_tasks_without_topk_and_deduplicates_results(memory):
    service, model = memory
    async with service.foreground():
        now = datetime.now(UTC)
        for index in range(15):
            for attempt in range(2):
                service.submit(
                    ContextEvent(
                        conversation_id="conversation",
                        request_id=f"task-{index}",
                        event_type="task_result",
                        timezone="UTC",
                        payload={
                            "run_id": f"run-{index}-{attempt}",
                            "execution_status": "COMPLETED",
                            "output_complete": True,
                        },
                    )
                )
        await service._queue.join()
        model.kind = "collection"
        model.collection_target = "tasks"
        model.time_range = TimeRange(start=now - timedelta(days=1), end=now + timedelta(days=1))
        result = await service.recall(query("今天完成了多少任务"))
        assert result.collection["total_matched"] == 15
        assert result.collection["returned_count"] == 15
        assert all(item["run_id"].endswith("-1") for item in result.collection["items"])


async def test_reindex_rebuilds_vectors_without_reextracting_facts(memory):
    service, model = memory
    receipt = service.submit(event("我住在北京"))
    await service.flush(receipt)
    count = len([r for r in model.requests if r.role == "memory_extract"])
    service.embeddings.model = "new-vector-model"
    await service.reindex()
    await service.flush()
    _, _, vectors = service.storage.snapshot()
    assert all(v["model_tag"].endswith("new-vector-model") for v in vectors.values())
    assert count == len([r for r in model.requests if r.role == "memory_extract"])


async def test_ambiguous_history_clarifies_then_reassesses_current_task(memory):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, ModelBindings
    from test_execution import graph_response, ready

    from karen import IntentRecognizer, IntentSession, Karen

    service, model = memory
    executor = FakeModelClient([graph_response(), {"draft": "依据所选来源写的草稿"}])
    intent_model = TaskIntentModel([ready()])
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=service.root_dir / "runs"),
        models=ModelBindings(executor, executor),
    )
    agent = Karen(intent=IntentRecognizer(intent_model), engine=engine, memory=service)
    reference = datetime(2026, 10, 3, 12, 54, tzinfo=UTC)
    async with service.foreground():
        service.submit(event("给甲客户写中文邮件", request="old-task"))
        model.dependency, model.history_status = "needed", "ambiguous"
        model.requires_task_selection = True
        turn = await agent.advance(
            IntentSession(
                conversation_id="conversation",
                timezone="Asia/Shanghai",
                reference_time_utc=reference,
            ),
            "改一下刚才那封邮件",
        )
        assert turn.result is None and "任务" in turn.session.questions[0]
        assert intent_model.assessments == [] and executor.requests == []
        await service._queue.join()
        waiting_rows = service.storage.event_rows(request_id=turn.session.request_id)
        assert len(waiting_rows) == 2
        assert all(service.storage.job(row["event_id"])["derived"] == "held" for row in waiting_rows)
        model.history_status = "selected"
        turn = await agent.advance(turn.session, "是给甲客户的那封")
        assert turn.result.execution_status == "COMPLETED"
        assert turn.session.goal.context["memory"]["history"]["status"] == "selected"
        assert turn.session.goal.context["timezone"] == "Asia/Shanghai"
        assert len(turn.session.goal.context["conversation"]) == 3
        assert intent_model.assessments[0].input_data["memory"]["history"]["messages"]
        query_requests = [r for r in model.requests if r.role == "memory_query"]
        assert all(
            r.input_data["current_time_utc"] == reference.isoformat() for r in query_requests
        )
        assert (
            intent_model.assessments[0].input_data["time_context"]["reference_time_utc"]
            == reference.isoformat()
        )
        agent.record_response(turn.session, "依据所选来源写的草稿")
    await service.flush()
    types = {
        row["event_type"] for row in service.storage.event_rows(request_id=turn.session.request_id)
    }
    assert types == {"user_message", "assistant_message", "goal_created", "task_result"}
    batches = [
        r.input_data for r in model.requests
        if r.role == "memory_extract" and "new_event_ids" in r.input_data
    ]
    assert len(batches) == 1 and len(batches[0]["new_event_ids"]) == 5
    assert [item["event_type"] for item in batches[0]["events"]] == [
        "user_message", "assistant_message", "user_message", "goal_created", "task_result",
    ]


@pytest.mark.parametrize("command", ["/cancel", "/finish"])
async def test_explicitly_closing_waiting_request_releases_memory(memory, command):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, ModelBindings
    from test_execution import ready

    from karen import IntentRecognizer, IntentSession, Karen
    from karen.task import TaskManager
    from karen.task.interaction import TaskInteraction

    service, model = memory
    service.submit(event("给甲客户写中文邮件", request="old-task"))
    await service.flush()
    model.dependency, model.history_status = "needed", "ambiguous"
    model.requires_task_selection = True
    executor = FakeModelClient()
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=service.root_dir / "runs"),
        models=ModelBindings(executor, executor),
    )
    agent = Karen(intent=IntentRecognizer(TaskIntentModel([ready()])), engine=engine, memory=service)
    manager = TaskManager(agent)
    interaction = TaskInteraction(manager, IntentSession(timezone="Asia/Shanghai"))
    try:
        await interaction.accept_input("/new 改一下刚才那封邮件")
        await manager.drain()
        task = next(iter(manager.tasks.values()))
        assert task.state == "waiting"
        await service.flush()
        assert not any("new_event_ids" in r.input_data for r in model.requests)
        await interaction.accept_input(f"{command} {task.task_id}")
        await service.flush()
        batches = [r.input_data["new_event_ids"] for r in model.requests
                   if "new_event_ids" in r.input_data]
        assert len(batches) == 1 and len(batches[0]) == 2
        assert not executor.requests
    finally:
        await manager.close()


async def test_independent_new_task_goal_does_not_inherit_previous_task_messages(memory):
    from dynamic_graph import DynamicGraphEngine, EngineConfig, ModelBindings
    from test_execution import graph_response, ready

    from karen import IntentRecognizer, IntentSession, Karen

    service, _ = memory
    executor = FakeModelClient(
        [graph_response(), {"draft": "第一封"}, graph_response(), {"draft": "第二封"}]
    )
    intent_model = TaskIntentModel([ready(), ready()])
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=service.root_dir / "runs"),
        models=ModelBindings(executor, executor),
    )
    agent = Karen(intent=IntentRecognizer(intent_model), engine=engine, memory=service)
    first = await agent.advance(IntentSession(timezone="UTC"), "写第一封邮件")
    second = await agent.advance(first.session, "写一封全新的邮件")
    assert first.session.request_id != second.session.request_id
    assert first.session.conversation_id == second.session.conversation_id
    assert len(second.session.messages) == 1
    assert second.session.goal.context["memory"]["history"]["messages"] == []
    assert len(intent_model.assessments[1].input_data["messages"]) == 1


async def test_metadata_and_vector_transaction_reject_invalid_batch_atomically(memory):
    service, _ = memory
    receipt = service.submit(event("我住在北京"))
    await service.flush(receipt)
    _, memories, original = service.storage.snapshot()
    with pytest.raises(ValueError, match="DIMENSIONS"):
        service.storage.save_vectors(list(memories.values()), [[1, 0], [1, 0, 0]], "test-model")
    assert service.storage.snapshot()[2] == original
    with pytest.raises(ValueError, match="ZERO"):
        service.storage.save_vectors(
            list(memories.values()),
            [[0, 0, 0, 0]] * len(memories),
            next(iter(original.values()))["model_tag"],
        )
    assert service.storage.snapshot()[2] == original


async def test_late_older_statement_cannot_overwrite_newer_fact(memory):
    service, _ = memory
    now = datetime.now(UTC)
    first = service.submit(event("我住在上海", occurred_at=now))
    await service.flush(first)
    late = service.submit(event("我搬到北京", request="late", occurred_at=now - timedelta(days=10)))
    # Historical ordering failure is retained rather than applied as a current change.
    for _ in range(3):
        for _ in range(100):
            job = service.storage.job(late.event_id)
            if job and (job["next_attempt_at"] > 0 or job["derived"] == "failed"):
                break
            await asyncio.sleep(0.01)
        service.storage.update_job(late.event_id, next_attempt_at=0)
    with pytest.raises(MemoryFlushError):
        await asyncio.wait_for(service.flush(late), 3)
    result = await service.recall(query("我现在住哪里"))
    assert [h.memory.value for h in result.m1 if not h.evidence_only] == ["上海"]


async def test_raw_write_failure_is_observable_and_close_reports_it(memory, monkeypatch):
    service, _ = memory

    def fail(*args):
        raise OSError("disk full: credential=never-print")

    monkeypatch.setattr(service.storage, "append", fail)
    receipt = service.submit(event("原始记录"))
    await service._queue.join()
    status = await service.write_status(receipt)
    assert status.raw == "failed" and status.error_code == "MEMORY_PERSISTENCE_FAILED"
    with pytest.raises(PersistenceError, match="MEMORY_PERSISTENCE_FAILED") as caught:
        await service.close()
    assert "credential" not in str(caught.value)


async def test_old_pending_job_is_extracted_even_with_more_than_twelve_later_events(memory):
    service, _ = memory
    async with service.foreground():
        first = service.submit(event("我住在北京"))
        for index in range(20):
            service.submit(event(f"澄清补充 {index}", kind="assistant_message"))
        await service._queue.join()
    await asyncio.wait_for(service.flush(first), 3)
    assert (await service.write_status(first)).derived == "committed"


def test_temporal_precision_and_current_historical_versions():
    from karen.context.contracts import QueryAnalysis, StoredMemory, TemporalValue
    from karen.context.retrieval import evidence_only, time_bounds

    date = TemporalValue(value="2026-09", precision="month", timezone="Asia/Shanghai")
    assert (time_bounds(date)[1] - time_bounds(date)[0]).days == 30
    now = datetime.now(UTC)
    old = StoredMemory(
        memory_id="old",
        layer="m1",
        text="北京",
        value="北京",
        sources=[],
        state="superseded",
        recorded_at=now,
        created_at=now,
        updated_at=now,
        request_id="old-task",
        valid_from=date,
        valid_to=TemporalValue(value="2026-10-02", precision="day", timezone="Asia/Shanghai"),
    )
    at = QueryAnalysis(
        search_text="居住", time_mode="effective_at", at=datetime(2026, 10, 1, tzinfo=UTC)
    )
    assert not evidence_only(old, at)
    boundary = at.model_copy(update={"at": datetime(2026, 9, 15, tzinfo=UTC)})
    assert evidence_only(old, boundary)
    assert evidence_only(old, QueryAnalysis(search_text="居住"))


async def test_query_never_obeys_rerank_invented_history_ids(memory):
    service, model = memory
    service.submit(event("我住在北京"))
    await service.flush()
    model.history_status = "selected"  # Invalid for an independent input.
    result = await service.recall(query("我住在哪个城市"))
    assert result.history.messages == []
    assert "RERANK_FAILED_FUSION_ORDER" in result.degradations


async def test_detail_search_budget_reports_partial_instead_of_no_evidence(memory):
    service, _ = memory
    async with service.foreground():
        for i in range(205):
            service.submit(event(f"消息 {i} 中文路径 /tmp/报告.html"))
        await service._queue.join()
        result = await service.search_details(DetailQuery(text="报告", request_id="task-1"))
        assert result.status == "partial" and 0 < result.scanned_events <= 200
        assert len(result.hits) == result.scanned_events


async def test_semantic_fact_matching_keeps_canonical_slot_when_new_key_differs(memory):
    service, model = memory
    first = service.submit(event("我住在北京"))
    await service.flush(first)
    model.fact_key = "user.home.city"
    second = service.submit(event("我搬到上海", request="task-2"))
    await service.flush(second)
    result = await service.recall(query("我现在住哪里"))
    assert {h.memory.fact_key for h in result.m1} == {"profile.residence.city"}
    assert [h.memory.value for h in result.m1 if not h.evidence_only] == ["上海"]


async def test_project_scope_does_not_leak_to_other_project(tmp_path):
    class ProjectModel(MemoryModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_extract":
                new = next(
                    e
                    for e in request.input_data["events"]
                    if e["event_id"] == request.input_data["new_event_id"]
                )
                for fact in response.payload["facts"]:
                    fact["scope"] = {"kind": "project", "project_id": new["project_id"]}
            return response

    memory = ContextMemory(root_dir=tmp_path, model=ProjectModel(), embeddings=LocalEmbeddings())
    await memory.start()
    try:
        record = event("我在北京办公").model_copy(update={"project_id": "project-A"})
        await memory.flush(memory.submit(record))
        assert (await memory.recall(query("北京办公"))).m1 == []
        matched = await memory.recall(
            query("北京办公").model_copy(update={"project_id": "project-A"})
        )
        assert matched.m1 and matched.m2
        unrelated = await memory.recall(
            query("北京办公").model_copy(update={"project_id": "project-B"})
        )
        assert unrelated.m1 == [] and unrelated.m2 == []
    finally:
        await memory.close()


async def test_credentials_are_redacted_with_json_pointer_metadata(memory):
    service, _ = memory
    async with service.foreground():
        record = event("DEEPSEEK_API_KEY=short-secret Authorization: Bearer sensitive-token")
        record.payload["DEEPSEEK_API_KEY"] = "dict-secret"
        receipt = service.submit(record)
        await service._queue.join()
        stored = service.storage.load_event(receipt.event_id)
        text = encode(stored.model_dump(mode="json"))
        assert all(
            secret not in text for secret in ("short-secret", "sensitive-token", "dict-secret")
        )
        assert stored.redacted_fields == ["/payload/content", "/payload/DEEPSEEK_API_KEY"]


async def test_collection_missing_time_range_requests_clarification_without_executing(memory):
    from dynamic_graph import DynamicGraphEngine, ModelBindings

    from karen import IntentRecognizer, IntentSession, Karen

    service, model = memory
    model.kind = "collection"
    intent = TaskIntentModel()
    agent = Karen(
        intent=IntentRecognizer(intent),
        engine=DynamicGraphEngine(models=ModelBindings(intent, intent)),
        memory=service,
    )
    turn = await agent.advance(IntentSession(timezone="UTC"), "列出所有完成的任务")
    assert turn.result is None and "时间范围" in turn.session.questions[0]
    assert intent.assessments == []


async def test_partial_index_coverage_is_reported_without_waiting_for_derivation(memory):
    service, _ = memory
    async with service.foreground():
        receipt = service.submit(event("我住在北京"))
        await service._queue.join()
        result = await service.recall(query("北京"))
        assert result.coverage["index"]["derived_pending"] == 1
        assert (await service.write_status(receipt)).derived == "pending"


async def test_uncertain_verification_keeps_only_marked_m2_not_personal_m1(tmp_path):
    class UncertainModel(MemoryModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_verify":
                for decision in response.payload["decisions"]:
                    decision.update(
                        verification="uncertain", operation="ignore", reason="可能只是引用"
                    )
            return response

    memory = ContextMemory(root_dir=tmp_path, model=UncertainModel(), embeddings=LocalEmbeddings())
    await memory.start()
    try:
        await memory.flush(memory.submit(event("可能住在北京")))
        _, memories, _ = memory.storage.snapshot()
        assert not any(m.layer == "m1" for m in memories.values())
        assert any(m.verification_state == "uncertain" for m in memories.values())
        assert all(m.sources[0].source_role == "user" for m in memories.values())
    finally:
        await memory.close()


async def test_result_metadata_overrides_model_guess_and_links_artifacts(tmp_path):
    class ResultModel(MemoryModel):
        async def generate(self, request):
            if request.role == "memory_extract":
                event_id = request.input_data["new_event_id"]
                return ModelResponse(
                    {
                        "summaries": [
                            {
                                "text": "已请求打开页面",
                                "event_kind": "task_result",
                                "outcome": {"execution_status": "COMPLETED"},
                                "actions": [{"status": "attempted"}],
                                "evidence": [
                                    {
                                        "event_id": event_id,
                                        "pointer": "/payload/outputs/answer",
                                        "quote": "已请求打开页面",
                                    }
                                ],
                            }
                        ]
                    }
                )
            return await super().generate(request)

    memory = ContextMemory(root_dir=tmp_path, model=ResultModel(), embeddings=LocalEmbeddings())
    await memory.start()
    try:
        record = ContextEvent(
            conversation_id="conversation",
            request_id="task",
            timezone="UTC",
            event_type="task_result",
            payload={
                "execution_status": "FAILED",
                "output_complete": False,
                "outputs": {"answer": "已请求打开页面"},
                "artifacts": [{"uri": "/tmp/page.html"}],
            },
        )
        await memory.flush(memory.submit(record))
        _, memories, _ = memory.storage.snapshot()
        summary = next(iter(memories.values()))
        assert summary.outcome["execution_status"] == "FAILED"
        assert summary.outcome["output_complete"] is False
        assert summary.artifact_refs == [{"uri": "/tmp/page.html"}]
    finally:
        await memory.close()


async def test_normal_cli_exit_waits_for_raw_persistence(tmp_path, monkeypatch):
    from dynamic_graph import FakeModelClient, RunResult

    from karen import TaskTurn, cli

    service = ContextMemory(root_dir=tmp_path, model=MemoryModel(), embeddings=LocalEmbeddings())
    task_store = cli.TaskStore
    monkeypatch.setattr(cli, "TaskStore", lambda _root: task_store(tmp_path / "cli-tasks"))
    monkeypatch.setattr(cli, "create_memory", lambda model, **kwargs: service)
    monkeypatch.setattr(cli, "create_observer", lambda: cli.Observer())
    monkeypatch.setattr(cli, "create_schedules", lambda *args: None)
    monkeypatch.setattr(cli, "create_workflows", lambda *args: None)
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    captured = []

    class DisplayAgent:
        async def advance(self, session, user_input, **kwargs):
            captured.append(service.submit(event(user_input)))
            return TaskTurn(
                session,
                RunResult(
                    run_id="result",
                    execution_status="COMPLETED",
                    output_complete=True,
                    outputs={"answer": "完成"},
                ),
            )

        def record_response(self, session, text, **kwargs):
            captured.append(service.submit(event(text, kind="assistant_message")))
            return ()

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: DisplayAgent())
    inputs = iter(["记录后退出", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    assert await cli.converse(timezone="UTC") == 0
    assert all(service.storage.load_event(receipt.event_id) for receipt in captured)


async def test_fusion_fallback_keeps_record_order_with_related_versions(memory):
    service, model = memory
    await service.flush(service.submit(event("我住在北京")))
    await service.flush(service.submit(event("我搬到上海", request="task-2")))
    model.fail_rank = True
    result = await service.recall(query("我住在哪里"))
    assert result.m1 and all(hit.relevance == "unverified" for hit in result.m1)
    assert [hit.fusion_rank for hit in result.m1] == sorted(hit.fusion_rank for hit in result.m1)
    assert {hit.memory.state for hit in result.m1} == {"active", "superseded"}


async def test_observation_tracks_background_changes_recall_and_degradation(tmp_path):
    from karen.observability import ObservedModel, Observer
    from karen.observability.viewer import TraceStore

    observer = Observer(tmp_path / "observability")
    await observer.start()
    backend = MemoryModel()
    service = ContextMemory(
        root_dir=tmp_path / "context",
        model=ObservedModel(backend, observer),
        embeddings=LocalEmbeddings(),
        observer=observer,
    )
    with observer.span("startup", request_id="unrelated-startup"):
        await service.start()
    trace_id = __import__("uuid").uuid4().hex
    try:
        with observer.span(
            "turn", trace_id=trace_id, request_id="task-1", conversation_id="conversation"
        ):
            receipt = service.submit(event("我住在北京"))
        await service.flush(receipt)
        backend.fail_rank = True
        with observer.span(
            "turn", trace_id=trace_id, request_id="task-1", conversation_id="conversation"
        ):
            result = await service.recall(query("我住在哪里"))
        assert "RERANK_FAILED_FUSION_ORDER" in result.degradations
    finally:
        await service.close()
        await observer.close()
    detail = TraceStore(observer.root_dir).trace(trace_id)
    assert {"memory.persisted", "memory.indexed", "memory.recalled"} <= {
        e["event_type"] for e in detail["events"]
    }
    derived = next(
        e
        for e in detail["events"]
        if e["stage"] == "memory.derive" and e["event_type"] == "span.started"
    )
    assert derived["source_trace_id"] == trace_id and derived["source_event_id"] == receipt.event_id
    assert derived["trace_id"] != trace_id
    assert derived["parent_span_id"] is None
    assert any(
        e["stage"] == "memory.commit"
        and e["event_type"] == "decision"
        and e["data"]["committed_memory_ids"]
        for e in detail["events"]
    )
    assert any(
        e["stage"] == "memory.recall.retrieve"
        and e["event_type"] == "decision"
        and e["data"]["fusion_order"]
        for e in detail["events"]
    )
    assert detail["checks"][2]["status"] == "pass"


def test_recovery_does_not_follow_links_outside_memory_directory(tmp_path):
    root = tmp_path / "context"
    storage = Storage(root)
    storage.initialize()
    outside = tmp_path / "outside.jsonl"
    outside.write_text("incomplete original data")
    (root / "m3" / "2026-10-03.jsonl").symlink_to(outside)
    with pytest.raises(PersistenceError, match="INVALID_MEMORY_PATH"):
        storage.recover()
    assert outside.read_text() == "incomplete original data"


async def test_unavailable_storage_preserves_history_dependency_for_clarification(
    memory, monkeypatch
):
    from dynamic_graph import DynamicGraphEngine, ModelBindings

    from karen import IntentRecognizer, IntentSession, Karen

    service, model = memory
    model.dependency = "needed"

    def unavailable(*args):
        raise PersistenceError("TEST_STORAGE_UNAVAILABLE")

    model.requires_task_selection = True
    monkeypatch.setattr(service.storage, "retrieval_snapshot", unavailable)
    intent = TaskIntentModel()
    agent = Karen(
        intent=IntentRecognizer(intent),
        engine=DynamicGraphEngine(models=ModelBindings(intent, intent)),
        memory=service,
    )
    turn = await agent.advance(IntentSession(timezone="UTC"), "继续修改刚才的页面")
    assert turn.result is None and turn.memory_result.status == "unavailable"
    assert turn.session.questions and intent.assessments == []


def test_long_version_chain_resolves_current_state_without_unbounded_history():
    from karen.context.contracts import StoredMemory
    from karen.context.retrieval import relation_bundle

    now = datetime.now(UTC)
    memories, reverse = {}, {}
    for i in range(100):
        mid = str(i)
        memories[mid] = StoredMemory(
            memory_id=mid,
            layer="m1",
            text=f"版本 {i}",
            state="active" if i == 99 else "superseded",
            fact_key="profile.residence.city",
            sources=[],
            recorded_at=now,
            created_at=now,
            updated_at=now,
            request_id=mid,
            supersedes=[str(i - 1)] if i else [],
        )
        if i:
            reverse[str(i - 1)] = [mid]
    assert relation_bundle("0", memories, reverse) == ["0", "99"]
    assert relation_bundle("99", memories, reverse) == ["99"]
    assert len(relation_bundle("0", memories, reverse, timeline=True)) == 100


async def test_bm25_failure_uses_vectors_and_reindex_rebuilds_keywords(memory):
    service, _ = memory
    await service.flush(service.submit(event("我长期住在北京")))
    with service.storage.connection() as conn:
        conn.execute("DROP TABLE memory_fts")
    result = await service.recall(query("我住在哪里"))
    assert result.m1 and "BM25_RECALL_UNAVAILABLE" in result.degradations
    await service.reindex()
    await service.flush()
    assert service.storage.keyword_ranks("北京")["m1"]


async def test_both_search_branches_unavailable_is_not_empty(memory):
    service, _ = memory
    await service.flush(service.submit(event("我长期住在北京")))
    with service.storage.connection() as conn:
        conn.execute("DROP TABLE memory_fts")
    service.embeddings.fail = True
    result = await service.recall(query("我住在哪里"))
    assert result.status == "unavailable"


async def test_failed_derivation_is_retried_after_restart_with_fixed_backend(tmp_path):
    model = MemoryModel()
    model.fail_extract = True
    first = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await first.start()
    receipt = first.submit(event("我住在北京"))
    with pytest.raises(MemoryFlushError):
        await first.flush(receipt)
    await first.close()
    second = ContextMemory(root_dir=tmp_path, model=MemoryModel(), embeddings=LocalEmbeddings())
    await second.start()
    try:
        await second.flush(receipt)
        assert (await second.write_status(receipt)).index == "indexed"
        assert (await second.recall(query("我住在哪里"))).m1
    finally:
        await second.close()


async def test_known_at_filters_future_raw_history_and_details(memory):
    service, model = memory
    past = datetime.now(UTC) - timedelta(days=2)
    async with service.foreground():
        service.submit(event("后来才生成的 /tmp/future.html"))
        await service._queue.join()
        model.time_mode, model.at, model.kind = "known_at", past, "detail"
        model.dependency, model.history_status = "needed", "selected"
        result = await service.recall(query("当时提到的页面是哪一个"))
        assert result.history.messages == [] and result.details == []
        assert result.snapshot_revision == 0
        assert result.history.status == "unavailable"
        assert not any(r.role == "memory_rerank" for r in model.requests)


async def test_rerank_failure_returns_candidates_without_claiming_relevance(memory):
    service, model = memory
    await service.flush(service.submit(event("我们需要研究这个问题")))
    model.fail_rank = True
    result = await service.recall(query("我们需要研究那个问题"))
    # Coarse candidates are not semantic matches or selected conversation history.
    generic = await service.recall(query("我们需要了解太阳的温度"))
    assert generic.m2 and all(hit.relevance == "unverified" for hit in generic.m2)
    assert generic.history.status != "selected" and generic.history.messages == []
    assert "RERANK_FAILED_FUSION_ORDER" in result.degradations


async def test_fusion_fallback_preserves_candidates_for_semantic_verification(tmp_path):
    class Model(MemoryModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_query":
                response.payload["entities"] = ["Orion device"]
                response.payload["needed_fact_keys"] = ["device.usage"]
            return response

    backend = Model()
    service = ContextMemory(root_dir=tmp_path, model=backend, embeddings=LocalEmbeddings())
    await service.start()
    try:
        for index, text in enumerate((
            "Orion device captures invoices.", "Orion device archives portraits.",
            "Nova device captures invoices.",
        )):
            await service.flush(service.submit(event(text, request=f"source-{index}")))
        backend.fail_rank = True
        broad = await service.recall(query("How can I improve Orion device?"))
        assert {h.memory.text for h in broad.m2} == {
            "Orion device captures invoices.", "Orion device archives portraits.",
            "Nova device captures invoices.",
        }
        assert all(h.relevance == "unverified" for h in broad.m2)
        assert [h.fusion_rank for h in broad.m2] == sorted(h.fusion_rank for h in broad.m2)
        backend.kind = "detail"
        specific = await service.recall(query("Orion device invoices quality"))
        assert {h.memory.text for h in specific.m2} == {h.memory.text for h in broad.m2}
        assert all(h.relevance == "unverified" for h in specific.m2)
        assert specific.history.status != "selected"
    finally:
        await service.close()


async def test_fusion_fallback_matches_original_quotes_when_summary_is_translated(tmp_path):
    class Model(MemoryModel):
        async def generate(self, request):
            result = await super().generate(request)
            if request.role == "memory_extract":
                result.payload["summaries"][0]["text"] = "用户昨天收到了新窑炉。"
            return result

    model = Model()
    model.kind, model.fail_rank = "detail", True
    service = ContextMemory(root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        original = "I got my ceramic kiln delivered yesterday."
        await service.flush(service.submit(event(original)))
        result = await service.recall(query("ceramic kiln delivery date"))
        assert [h.memory.text for h in result.m2] == ["用户昨天收到了新窑炉。"]
        assert [h.text for h in result.details] == [original]
        assert all(h.relevance == "unverified" for h in result.m2)
        assert "RERANK_FAILED_FUSION_ORDER" in result.degradations
        unrelated = await service.recall(query("ceramic workshop registration"))
        assert unrelated.m2 and all(h.relevance == "unverified" for h in unrelated.m2)
        assert unrelated.history.status != "selected"
    finally:
        await service.close()


async def test_detail_recall_does_not_return_the_excluded_current_question(memory):
    service, model = memory
    question = "ceramic kiln delivery date?"
    receipt = service.submit(event(question))
    await service.flush(receipt)
    model.kind = "detail"
    result = await service.recall(query(question).model_copy(
        update={"exclude_event_ids": [receipt.event_id]}
    ))
    assert result.m1 == [] and result.m2 == []
    assert result.details == []


async def test_assistant_echo_keeps_summary_without_reverifying_personal_facts(tmp_path):
    class Model(MemoryModel):
        fail_verify = False

        async def generate(self, request):
            if self.fail_verify and request.role == "memory_verify":
                raise ModelCallError("TEST_AUTH_FAILED", "must not verify assistant facts")
            return await super().generate(request)

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        await service.flush(service.submit(event("我住在北京")))
        model.fail_verify = True
        echo = event("你住在北京", kind="assistant_message")
        await service.flush(service.submit(echo))
        _, stored, _ = service.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert len(facts) == 1 and len(facts[0].sources) == 1
        assert any(m.layer == "m2" and m.text == "你住在北京" for m in stored.values())
    finally:
        await service.close()


@pytest.mark.parametrize(
    "canonical,succeeds", [({"city": "京都"}, True), ({"city": "大阪"}, False)]
)
async def test_equivalent_fact_representation_reinforces_canonical_value(
    tmp_path, canonical, succeeds
):
    class Model(MemoryModel):
        async def generate(self, request):
            from dynamic_graph.models.client import ModelResponse

            data = request.input_data
            if request.role == "memory_extract":
                current = next(e for e in data["events"] if e["event_id"] == data["new_event_id"])
                return ModelResponse(
                    {
                        "facts": [
                            {
                                "candidate_id": "residence",
                                "fact_key": "profile.residence.city",
                                "value": {"name": "京都"}
                                if current["request_id"] == "second"
                                else {"city": "京都"},
                                "text": "用户住在京都",
                                "evidence": [
                                    {
                                        "event_id": current["event_id"],
                                        "pointer": "/payload/content",
                                        "quote": current["payload"]["content"],
                                    }
                                ],
                            }
                        ],
                        "summaries": [],
                    }
                )
            if request.role == "memory_verify":
                old = data["existing"]
                return ModelResponse(
                    {
                        "decisions": [
                            {
                                "candidate_id": "residence",
                                "verification": "supported",
                                "operation": "reinforce" if old else "new",
                                "matched_ids": [old[0]["memory_id"]] if old else [],
                                "canonical_value": canonical if old else None,
                                "reason": "同一事实，不同表示，保留既有值",
                            }
                        ]
                    }
                )
            return await super().generate(request)

    service = ContextMemory(
        root_dir=tmp_path / "context", model=Model(), embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        await service.flush(service.submit(event("我住在京都", request="first")))
        second = service.submit(event("我现在仍住在京都", request="second"))
        if succeeds:
            await service.flush(second)
        else:
            with pytest.raises(MemoryFlushError):
                await service.flush(second)
        _, stored, _ = service.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert len(facts) == 1 and facts[0].value == {"city": "京都"}
        assert len(facts[0].sources) == (2 if succeeds else 1)
        assert facts[0].state == "active"
    finally:
        await service.close()


async def test_invalid_verification_is_repaired_before_atomic_commit(tmp_path):
    class Model(MemoryModel):
        repairs = 0

        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_verify" and request.input_data["existing"]:
                if "validation_error" in request.input_data:
                    self.repairs += 1
                else:
                    response.payload["decisions"][0]["operation"] = "new"
            return response

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        await service.flush(service.submit(event("我住在北京", request="one")))
        await service.flush(service.submit(event("我住在北京", request="two")))
        _, stored, _ = service.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert len(facts) == 1 and len(facts[0].sources) == 2
        assert model.repairs == 1
    finally:
        await service.close()


@pytest.mark.parametrize("invalid", ["unknown", ["completed"]])
async def test_invalid_summary_action_is_repaired_before_caching(tmp_path, invalid):
    class Model(MemoryModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_extract":
                response.payload["summaries"][0]["actions"] = [
                    {"status": "completed" if "validation_error" in request.input_data else invalid}
                ]
            return response

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        receipt = service.submit(event("已经给出草稿", kind="assistant_message"))
        await service.flush(receipt)
        _, stored, _ = service.storage.snapshot()
        assert next(m for m in stored.values() if m.layer == "m2").actions == [
            {"status": "completed"}
        ]
        status = await service.write_status(receipt)
        assert status.derived == "committed" and status.attempts == 0
        assert len([r for r in model.requests if r.role == "memory_extract"]) == 2
    finally:
        await service.close()


async def test_invalid_source_quote_is_repaired_and_never_cached_as_evidence(tmp_path):
    class Model(MemoryModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_extract" and "validation_error" not in request.input_data:
                response.payload["summaries"][0]["evidence"][0]["quote"] = "不存在的原文"
            return response

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        receipt = service.submit(event("我喜欢做陶艺"))
        await service.flush(receipt)
        _, stored, _ = service.storage.snapshot()
        assert next(iter(stored.values())).sources[0].quote == "我喜欢做陶艺"
        assert "不存在的原文" not in service.storage.job(receipt.event_id)["extraction"]
        status = await service.write_status(receipt)
        assert status.attempts == 0
        repaired = next(r for r in model.requests if "validation_error" in r.input_data)
        feedback = repaired.input_data["validation_error"]
        assert feedback["code"] == "INVALID_SOURCE_QUOTE"
        assert feedback["invalid_evidence"]["event_id"] == receipt.event_id
        assert feedback["invalid_evidence"]["quote"] == "不存在的原文"
    finally:
        await service.close()


async def test_invalid_coexist_match_explains_conflicting_slots_before_atomic_repair(tmp_path):
    class Model(MemoryModel):
        async def generate(self, request):
            self.requests.append(request)
            data = request.input_data
            if request.role == "memory_extract":
                current = next(e for e in data["events"] if e["event_id"] == data["new_event_id"])
                text = current["payload"]["content"]
                key = {"我会录音": "skill.audio", "我会剪辑": "skill.video"}.get(
                    text, "skill.media"
                )
                evidence = [
                    {"event_id": current["event_id"], "pointer": "/payload/content", "quote": text}
                ]
                return ModelResponse(
                    {
                        "facts": [
                            {
                                "candidate_id": "skill",
                                "fact_key": key,
                                "value": text,
                                "text": text,
                                "evidence": evidence,
                            }
                        ],
                        "summaries": [
                            {"text": text, "event_kind": "statement", "evidence": evidence}
                        ],
                    }
                )
            if request.role == "memory_verify":
                combined = data["candidates"][0]["fact_key"] == "skill.media"
                if combined and "validation_error" in data:
                    feedback = data["validation_error"]
                    assert feedback["code"] == "INVALID_COEXISTING_FACT"
                    assert feedback["candidate_id"] == "skill"
                    assert {m["fact_key"] for m in feedback["matched_facts"]} == {
                        "skill.audio",
                        "skill.video",
                    }
                    operation, verification, matched = "ignore", "uncertain", []
                else:
                    operation, verification = (
                        ("coexist", "supported") if combined else ("new", "supported")
                    )
                    matched = [m["memory_id"] for m in data["existing"]] if combined else []
                return ModelResponse(
                    {
                        "decisions": [
                            {
                                "candidate_id": "skill",
                                "verification": verification,
                                "operation": operation,
                                "matched_ids": matched,
                                "reason": "两项独立技能的合并表述不更新同一属性",
                            }
                        ]
                    }
                )
            raise AssertionError(request.role)

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        for text in ["我会录音", "我会剪辑"]:
            await service.flush(service.submit(event(text)))
        receipt = service.submit(event("我会录音和剪辑"))
        await service.flush(receipt)
        _, stored, _ = service.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert {m.fact_key for m in facts} == {"skill.audio", "skill.video"}
        assert all(m.state == "active" for m in facts)
        assert any(m.layer == "m2" and m.text == "我会录音和剪辑" for m in stored.values())
        status = await service.write_status(receipt)
        assert status.derived == "committed" and status.attempts == 0
    finally:
        await service.close()


@pytest.mark.parametrize("operation,succeeds", [("coexist", True), ("new", False)])
async def test_compatible_values_in_same_fact_slot_keep_both_active(tmp_path, operation, succeeds):
    class Model(MemoryModel):
        async def generate(self, request):
            from dynamic_graph.models.client import ModelResponse

            data = request.input_data
            if request.role == "memory_extract":
                current = next(e for e in data["events"] if e["event_id"] == data["new_event_id"])
                value = current["payload"]["content"]
                return ModelResponse(
                    {
                        "facts": [
                            {
                                "candidate_id": "interest",
                                "fact_key": "interest.activities",
                                "value": value,
                                "text": value,
                                "evidence": [
                                    {
                                        "event_id": current["event_id"],
                                        "pointer": "/payload/content",
                                        "quote": value,
                                    }
                                ],
                            }
                        ],
                        "summaries": [],
                    }
                )
            if request.role == "memory_verify":
                old = data["existing"]
                return ModelResponse(
                    {
                        "decisions": [
                            {
                                "candidate_id": "interest",
                                "verification": "supported",
                                "operation": operation if old else "new",
                                "matched_ids": [old[0]["memory_id"]]
                                if old and operation == "coexist"
                                else [],
                                "reason": "不同兴趣可以并存，不表示撤销旧兴趣",
                            }
                        ]
                    }
                )
            return await super().generate(request)

    memory = ContextMemory(
        root_dir=tmp_path / "context", model=Model(), embeddings=LocalEmbeddings()
    )
    await memory.start()
    try:
        await memory.flush(memory.submit(event("我喜欢摄影", request="first")))
        second = memory.submit(event("我也喜欢游泳", request="second"))
        if succeeds:
            await memory.flush(second)
        else:
            with pytest.raises(MemoryFlushError):
                await memory.flush(second)
        _, stored, _ = memory.storage.snapshot()
        facts = [m for m in stored.values() if m.layer == "m1"]
        assert {m.value for m in facts} == (
            {"我喜欢摄影", "我也喜欢游泳"} if succeeds else {"我喜欢摄影"}
        )
        assert all(m.state == "active" and not m.supersedes and not m.corrects for m in facts)
    finally:
        await memory.close()


async def test_processing_diagnostics_do_not_crowd_out_memory_evidence(memory):
    service, backend = memory
    await service.flush(service.submit(event("我住在北京")))
    revision, stored, _ = service.storage.snapshot()
    original = next(m for m in stored.values() if m.layer == "m1")
    service.storage.commit_memories(
        original.sources[0].event_id,
        [original.model_copy(update={"verification_reason": "核验过程" * 10000})],
        revision,
    )
    result = await service.recall(query("我住哪里？"))
    assert result.m1 and result.m1[0].memory.value == "北京"
    context = result.context()
    entry = context["m1"][0]["memory"]
    assert "verification_reason" not in entry and "created_at" not in entry
    assert entry["sources"] and entry["state"] == "active"
    assert entry["recorded_at"] and entry["scope"] and entry["valid_from"] is None
    assert result.m1[0].memory.verification_reason == "核验过程" * 10000
    requests = [r for r in backend.requests if r.role == "memory_rerank"]
    assert "verification_reason" not in requests[-1].input_data["memories"][0]
    assert "history_status=none" in requests[-1].task_instruction
    assert "候选不足以唯一关联" not in requests[-1].task_instruction


async def test_large_processing_payloads_do_not_remove_coarse_recall_candidates(memory):
    service, backend = memory
    for name in ("远星", "星海"):
        await service.flush(service.submit(event(f"{name}活动共七天。", request=name)))
    revision, records, _ = service.storage.snapshot()
    summaries = [m for m in records.values() if m.layer == "m2"]
    for summary in summaries:
        service.storage.commit_memories(
            summary.sources[0].event_id,
            [summary.model_copy(update={"outcome": {"details": "过程详情" * 12000}})],
            revision,
        )
        revision, _, _ = service.storage.snapshot()
    backend.kind = "detail"
    await service.recall(query("远星和星海各持续多久"))
    ranking = [r for r in backend.requests if r.role == "memory_rerank"][-1]
    assert {m["request_id"] for m in ranking.input_data["memories"]} == {"远星", "星海"}
    assert len(encode(ranking.input_data).encode()) <= service.budgets.rerank_input_bytes
    assert all(m["sources"] and m["recorded_at"] for m in ranking.input_data["memories"])


@pytest.mark.parametrize(
    "syntax", [None, {"message": "Expecting value", "line": 1, "column": 27, "position": 26}]
)
async def test_invalid_model_json_is_supplied_to_bounded_memory_repair(tmp_path, syntax):
    class Model(MemoryModel):
        raw = '{"facts": [], "summaries": [broken]}'
        repaired = False

        async def generate(self, request):
            if request.role == "memory_extract":
                if "validation_error" not in request.input_data:
                    raise ModelCallError(
                        "MODEL_RESPONSE_INVALID",
                        "Invalid generated JSON",
                        raw_response=self.raw,
                        details={"json_syntax": syntax} if syntax else {},
                    )
                assert request.input_data["previous_response"] == self.raw
                assert request.input_data["validation_error"].get("json_syntax") == syntax
                self.repaired = True
            return await super().generate(request)

    model = Model()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings()
    )
    await service.start()
    try:
        await service.flush(service.submit(event("用户提到花园", kind="assistant_message")))
        assert model.repaired
        _, stored, _ = service.storage.snapshot()
        assert any(m.layer == "m2" for m in stored.values())
    finally:
        await service.close()


@pytest.mark.parametrize("body", ["中文记录" * 3000, 'quote: "\\\\"\n' * 3000])
def test_history_budget_retains_both_roles_and_source_locators(body):
    from karen.context.retrieval import fit_history_messages

    original = [
        {"event_id": "user", "role": "user", "content": body,
         "truncated": False, "source": {"event_id": "user"}},
        {"event_id": "assistant", "role": "assistant", "content": body,
         "truncated": False, "source": {"event_id": "assistant"}},
    ]
    packed = fit_history_messages(original, 2048)
    assert len(encode(packed).encode()) <= 2048
    assert len(packed) == 2
    assert all(message["content"] and message["truncated"] for message in packed)
    assert [message["source"] for message in packed] == [message["source"] for message in original]
    assert all(message["content"] == body and not message["truncated"] for message in original)


async def test_history_identity_survives_raw_message_budget_limit(memory):
    service, model = memory
    async with service.foreground():
        service.submit(event("上次的方案内容。" * 1600, request="identified-task"))
        service.submit(
            event("方案补充细节。" * 1600, request="identified-task", kind="assistant_message")
        )
        model.dependency, model.history_status = "needed", "selected"
        result = await service.recall(query("继续上次的方案"))
        assert result.history.status == "selected"
        assert not result.history.complete
        assert len(result.history.messages) == 2
        assert {m["role"] for m in result.history.messages} == {"user", "assistant"}
        assert all(m["content"] and m["truncated"] for m in result.history.messages)
        assert len(encode(result.context()).encode()) <= 12 * 1024
        assert result.related_request_ids == ["identified-task"]
        assert "HISTORY_BUDGET_LIMIT" in result.degradations
        assert not result.coverage["complete"]


@pytest.mark.parametrize("relevance", ["relevant", "uncertain"])
async def test_detail_recall_expands_selected_task_and_respects_known_at(memory, relevance):
    from dynamic_graph import ModelResponse

    service, model = memory
    past = datetime.now(UTC) + timedelta(minutes=1)
    anchor = event(
        "星海活动的记录", request="selected-activity", occurred_at=past - timedelta(hours=2)
    )
    await service.flush(service.submit(anchor))
    async with service.foreground():
        service.submit(
            event(
                "活动持续了七天。",
                request="selected-activity",
                occurred_at=past - timedelta(hours=1),
            )
        )
        service.submit(
            event(
                "活动后来延长到九天。",
                request="selected-activity",
                occurred_at=past + timedelta(hours=1),
            )
        )
        service.submit(
            event(
                "另一项活动持续十二天。",
                request="unrelated-activity",
                occurred_at=past - timedelta(hours=1),
            )
        )
        original_generate = model.generate

        async def generate(request):
            if request.role == "memory_query":
                return ModelResponse(
                    {
                        "search_text": "星海",
                        "kind": "detail",
                        "time_mode": "known_at",
                        "at": past.isoformat(),
                    }
                )
            response = await original_generate(request)
            if request.role == "memory_rerank":
                for candidate in response.payload["ranking"]:
                    candidate["relevance"] = relevance
            return response

        model.generate = generate
        result = await service.recall(query("当时星海活动持续多久"))
        texts = [hit.text for hit in result.details]
        assert "活动持续了七天。" in texts
        assert not any("九天" in text or "十二天" in text for text in texts)
        for hit in result.details:
            assert (await service.load_event(hit.source.event_id)).request_id == "selected-activity"


async def test_detail_context_preserves_original_sequence_when_timestamps_match(memory):
    service, model = memory
    instant = datetime.now(UTC)
    first = service.submit(event("这项活动叫远星。", occurred_at=instant))
    second = service.submit(event("共七天。", occurred_at=instant))
    await service.flush()
    model.kind = "detail"
    result = await service.recall(query("远星持续了多久"))
    assert [hit.text for hit in result.details] == ["这项活动叫远星。", "共七天。"]
    assert [hit.source.sequence for hit in result.details] == [first.sequence, second.sequence]
    assert {hit.request_id for hit in result.details} == {"task-1"}


async def test_detail_budget_keeps_adjacent_reply_without_repeated_query_terms(memory):
    service, model = memory
    await service.flush(service.submit(event("星海活动记录", request="selected-activity")))
    duration_reply = "共七天。" + "期间按日程安排开展其他体验。" * 40
    async with service.foreground():
        service.submit(event("星海活动在岛上举行。", request="selected-activity"))
        bridge_text = "好的，接下来仍围绕星海活动补充具体时间。" + "背景解释。" * 150
        service.submit(event(bridge_text, request="selected-activity", kind="assistant_message"))
        service.submit(event(duration_reply, request="selected-activity"))
        for i in range(20):
            service.submit(
                event(
                    f"星海活动后续资料第{i}项。" + "交通与景点信息。" * 40,
                    request="selected-activity",
                )
            )
        service.submit(event("另一个活动共十二天。", request="unrelated-activity"))
        model.kind = "detail"
        result = await service.recall(query("星海活动持续多久"))
        assert duration_reply in [hit.text for hit in result.details]
        duration_hit = next(hit for hit in result.details if hit.text == duration_reply)
        assert duration_hit.source.quote == duration_reply[:1000]
        assert (await service.load_event(duration_hit.source.event_id)).payload[
            "content"
        ] == duration_reply
        assert not any("十二天" in hit.text for hit in result.details)
        bridge = next(hit for hit in result.details if hit.text.startswith("好的，接下来"))
        assert bridge.truncated and bridge.text == bridge_text[:600]
        assert (await service.load_event(bridge.source.event_id)).payload["content"] == bridge_text
        assert len(encode(result.context()).encode()) <= 12 * 1024


async def test_context_envelope_pressure_retains_priority_evidence_across_tasks(memory):
    service, model = memory
    for task in ("rail-estimate", "taxi-estimate"):
        await service.flush(service.submit(event("旅行交通费用记录", request=task)))
    original_generate = model.generate

    async def generate(request):
        response = await original_generate(request)
        if request.role == "memory_rerank":
            response.payload["history_reason"] = "已核查当前交通费用问题与旅行记录之间的关联。" * 20
        return response

    model.generate = generate
    model.kind = "detail"
    async with service.foreground():
        service.submit(event("火车交通费用17美元。", request="rail-estimate"))
        service.submit(event("出租车交通费用95美元。", request="taxi-estimate"))
        for task in ("rail-estimate", "taxi-estimate"):
            for index in range(12):
                service.submit(
                    event(
                        f"交通费用附带背景{index}。" + "预订方式与路线介绍。" * 30,
                        request=task,
                    )
                )
        result = await service.recall(query("旅行交通费用差额"))
        texts = [hit.text for hit in result.details]
        assert "火车交通费用17美元。" in texts
        assert "出租车交通费用95美元。" in texts
        assert len(encode(result.context()).encode()) <= 12 * 1024
        assert not result.coverage["complete"] and result.status == "degraded"
        for hit in result.details:
            assert (await service.load_event(hit.source.event_id)).payload["content"] == hit.text


async def test_detail_recall_keeps_new_source_when_its_summary_does_not_fit(memory):
    service, model = memory
    old_text = "最近三个月，我完成了17次观测。"
    new_text = "最近三个月，我已经完成了18次观测。" + "记录过程与所见现象。" * 70
    await service.flush(service.submit(event(old_text, request="observations")))
    newer = service.submit(event(new_text, request="observations"))
    await service.flush(newer)
    revision, records, _ = service.storage.snapshot()
    newer_summary = next(m for m in records.values() if m.sources[0].event_id == newer.event_id)
    older_summary = next(m for m in records.values() if m.text == old_text)
    service.storage.commit_memories(
        older_summary.sources[0].event_id,
        [older_summary.model_copy(update={"outcome": {"background": "旧过程" * 250}})],
        revision,
    )
    revision, _, _ = service.storage.snapshot()
    service.storage.commit_memories(
        newer.event_id,
        [newer_summary.model_copy(update={"outcome": {"background": "过程背景" * 4000}})],
        revision,
    )
    model.kind = "detail"
    detail_queries = []
    search_details = service.search_details

    async def capture_details(detail_query):
        detail_queries.append(detail_query)
        return await search_details(detail_query)

    service.search_details = capture_details
    async with service.foreground():
        for i in range(15):
            service.submit(
                event(
                    ("最近三个月完成了多少次观测？背景讨论。" if i == 8 else f"观测安排补充第{i}项。")
                    + "未来日程与交通说明。" * 50,
                    request="observations",
                )
            )
        service.submit(event("另一个对象共99次。", request="unrelated"))
        result = await service.recall(query("最近三个月完成了多少次观测？"))
        assert newer_summary.memory_id in {h.memory.memory_id for h in result.m2}
        assert newer.event_id in {source.event_id for source in detail_queries[0].sources}
        assert new_text in [hit.text for hit in result.details]
        assert not any("99次" in hit.text for hit in result.details)
        assert len(encode(result.context()).encode()) <= 12 * 1024
        assert "outcome" not in next(
            h["memory"] for h in result.context()["m2"]
            if h["memory"]["memory_id"] == newer_summary.memory_id
        )
        assert (await service.load_event(newer.event_id)).payload["content"] == new_text


async def test_old_only_summary_cannot_poison_new_event_derivation(tmp_path):
    class Model(MemoryModel):
        previous = None

        async def generate(self, request):
            result = await super().generate(request)
            if request.role == "memory_extract":
                current = request.input_data["new_event_id"]
                if self.previous is not None:
                    result.payload["summaries"].append(
                        {
                            "text": "重复旧摘要",
                            "event_kind": "statement",
                            "evidence": [
                                {
                                    "event_id": self.previous,
                                    "pointer": "/payload/content",
                                    "quote": "不匹配的旧原文",
                                }
                            ],
                        }
                    )
                self.previous = current
            return result

    service = ContextMemory(root_dir=tmp_path, model=Model(), embeddings=LocalEmbeddings())
    await service.start()
    try:
        await service.flush(service.submit(event("项目叫远星。")))
        await service.flush(service.submit(event("本次补充进度：完成初稿。")))
        _, records, _ = service.storage.snapshot()
        summaries = [m.text for m in records.values() if m.layer == "m2"]
        assert set(summaries) == {"项目叫远星。", "本次补充进度：完成初稿。"}
    finally:
        await service.close()


async def test_dense_source_list_does_not_crowd_out_other_relevant_evidence(memory):
    service, model = memory
    receipts = []
    for i in range(12):
        receipt = service.submit(event(f"设备使用背景说明{i}。", request="device-background"))
        await service.flush(receipt)
        receipts.append(receipt)
    quoted = service.submit(event("第二种模式的处理时长是37分钟。", request="device-duration"))
    await service.flush(quoted)
    revision, records, _ = service.storage.snapshot()
    by_event = {m.sources[0].event_id: m for m in records.values() if m.layer == "m2"}
    dense = by_event[receipts[0].event_id]
    service.storage.commit_memories(
        receipts[0].event_id,
        [dense.model_copy(update={"sources": [by_event[r.event_id].sources[0] for r in receipts]})],
        revision,
    )
    relevant_ids = {dense.memory_id, by_event[quoted.event_id].memory_id}
    generate = model.generate

    async def rank_selected(request):
        response = await generate(request)
        if request.role == "memory_rerank":
            response.payload["ranking"].sort(key=lambda r: r["memory_id"] != dense.memory_id)
            for row in response.payload["ranking"]:
                row["relevance"] = "relevant" if row["memory_id"] in relevant_ids else "irrelevant"
        return response

    model.generate = rank_selected
    model.kind = "detail"
    detail_queries = []
    search_details = service.search_details

    async def capture_details(detail_query):
        detail_queries.append(detail_query)
        return await search_details(detail_query)

    service.search_details = capture_details
    result = await service.recall(query("设备第二种模式的处理时长"))
    assert len(detail_queries[0].sources) == 12
    assert quoted.event_id in {source.event_id for source in detail_queries[0].sources}
    assert "第二种模式的处理时长是37分钟。" in [hit.text for hit in result.details]
    assert "DETAIL_SOURCE_BUDGET_LIMIT" in result.degradations
    assert len(encode(result.context()).encode()) <= 12 * 1024


async def test_distinct_user_uses_survive_verbose_assistant_guidance(memory):
    service, model = memory
    evidence = []
    for text in ("设备曾用于录制语音。", "我想尝试设备的视频剪辑功能。"):
        receipt = service.submit(event(text, request=text))
        await service.flush(receipt)
        evidence.append(receipt.event_id)
    assistant = event("设备通用说明。" + "调整参数并检查设置。" * 120,
                      request="guide", kind="assistant_message")
    await service.flush(service.submit(assistant))
    generate = model.generate

    async def rank_guidance_first(request):
        response = await generate(request)
        if request.role == "memory_rerank":
            records = {r["memory_id"]: r for r in request.input_data["memories"]}
            response.payload["ranking"].sort(key=lambda r: not any(
                request.input_data["sources"][ref]["source_role"] == "assistant"
                for ref in records[r["memory_id"]]["sources"]
            ))
        return response

    model.generate = rank_guidance_first
    result = await service.recall(query("设备的使用效果怎样改善？"))
    assert {s.event_id for h in result.m2 for s in h.memory.sources} >= set(evidence)
    assert all(h.memory.sources[0].source_role == "user" for h in result.m2[:2])
    assert len(encode(result.context()).encode()) <= 12 * 1024
    assert all("fusion_rank" not in h and "vector_score" not in h for h in result.context()["m2"])


async def test_overlapping_summaries_keep_later_user_values_before_reranking(memory):
    service, model = memory
    receipts = []
    for index in range(10):
        receipt = service.submit(event(
            f"设备处理时长的旧说明{index}。" + "重复操作步骤和参数介绍。" * 120,
            request="device", kind="assistant_message",
        ))
        await service.flush(receipt)
        receipts.append(receipt)
    for text in ("设备第一种模式需要19分钟。", "设备第二种模式需要46分钟。"):
        receipt = service.submit(event(text, request="device"))
        await service.flush(receipt)
        receipts.append(receipt)
    revision, records, _ = service.storage.snapshot()
    by_event = {m.sources[0].event_id: m for m in records.values() if m.layer == "m2"}
    changes = []
    for index, receipt in enumerate(receipts):
        record = by_event[receipt.event_id]
        changes.append(record.model_copy(update={
            "text": "旧操作说明。" * 600 + record.text,
            "sources": [by_event[r.event_id].sources[0] for r in receipts[:index + 1]],
        }))
    service.storage.commit_memories(receipts[-1].event_id, changes, revision)
    model.kind = "detail"
    generate = model.generate
    ranking_input = {}

    async def capture_ranking(request):
        if request.role == "memory_rerank":
            ranking_input.update(request.input_data)
        return await generate(request)

    model.generate = capture_ranking
    result = await service.recall(query("设备两种模式的处理时长相差多少？"))
    user_ids = {by_event[r.event_id].memory_id for r in receipts[-2:]}
    assert user_ids <= set(ranking_input["primary_ids"])
    projected = encode(ranking_input)
    assert "19分钟" in projected and "46分钟" in projected
    context = result.context()
    assert user_ids <= {hit["memory"]["memory_id"] for hit in context["m2"]}
    assert "19分钟" in encode(context) and "46分钟" in encode(context)
    assert len(encode(context).encode()) <= 12 * 1024
    _, stored, _ = service.storage.snapshot()
    assert stored[changes[-1].memory_id].sources == changes[-1].sources
    assert stored[changes[-1].memory_id].text == changes[-1].text


@pytest.mark.parametrize("code", ["MODEL_RESPONSE_INVALID", "MODEL_RESPONSE_TRUNCATED"])
@pytest.mark.parametrize("recovers", [True, False])
async def test_content_repair_reduces_scope_and_does_not_repeat_the_same_job(tmp_path, code, recovers):
    class Model(MemoryModel):
        calls = []

        async def generate(self, request):
            if request.role == "memory_extract":
                new = next(e for e in request.input_data["events"]
                           if e["event_id"] == request.input_data["new_event_id"])
                if new["payload"].get("content") == "新的设备观察。":
                    self.calls.append(request)
                    if len(self.calls) == 1 or not recovers:
                        raise ModelCallError(code, "Invalid content", retryable=True,
                                             raw_response="{" + "broken" * 1000,
                                             usage={"input_tokens": 10, "output_tokens": 20})
            return await super().generate(request)

    model = Model()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        for index in range(6):
            await service.flush(service.submit(event(f"设备背景{index}。")))
        receipt = service.submit(event("新的设备观察。"))
        if recovers:
            await service.flush(receipt)
            assert (await service.write_status(receipt)).derived == "committed"
        else:
            with pytest.raises(MemoryFlushError):
                await service.flush(receipt)
            status = await service.write_status(receipt)
            assert status.derived == "failed" and status.attempts == 1 and status.error_code == code
        assert len(model.calls) == 2
        first, repaired = model.calls
        assert len(first.input_data["events"]) == 7 and len(repaired.input_data["events"]) == 4
        assert repaired.input_data["events"][-1]["event_id"] == receipt.event_id
        assert repaired.input_data["previous_response_truncated"]
        if code == "MODEL_RESPONSE_TRUNCATED":
            assert "previous_response" not in repaired.input_data
        assert first.max_output_tokens == 8192
        assert repaired.max_output_tokens == (16384 if code == "MODEL_RESPONSE_TRUNCATED" else 8192)
        assert 0 < repaired.timeout_seconds <= first.timeout_seconds
        assert (await service.load_event(receipt.event_id)).payload["content"] == "新的设备观察。"
        following = service.submit(event("其他设备的独立记录。", request="other-device"))
        await service.flush(following)
        assert (await service.write_status(following)).derived == "committed"
    finally:
        await service.close()


@pytest.mark.parametrize("text,quote,expected", [
    ("* **视界测量**: 处理时长是 **35分钟**。", "视界测量: 处理时长是 35分钟。", "**视界测量**: 处理时长是 **35分钟**。"),
    ("说明：**视界测量**，需要35分钟。", "视界测量，需要35分钟。", "**视界测量**，需要35分钟。"),
])
async def test_source_resolution_restores_actual_continuous_bold_span(memory, text, quote, expected):
    service, _ = memory
    raw = event(text)
    await service.flush(service.submit(raw))
    source = service.storage.source(Evidence(
        event_id=raw.event_id, pointer="/payload/content", quote=quote,
    ), {raw.event_id: raw})
    assert source.quote == expected and source.quote in text
    assert (await service.load_event(raw.event_id)).payload["content"] == text


@pytest.mark.parametrize("text,quote", [
    ("**视界测量**需要35分钟。", "视界测量需要36分钟。"),
    ("**视界测量**需要35分钟。", "视界测量耗时35分钟。"),
    ("**设备**: 需要35分钟，**设备**: 需要35分钟。", "设备: 需要35分钟"),
    ("`a ** b ** c`", "a  b  c"),
    ("```\na ** b ** c\n```", "a  b  c"),
    ("a**b**c", "abc"),
    ("**标记**" + "背景" * 20000, "标记背景"),
], ids=["numeric", "reword", "ambiguous", "inline-code", "fenced-code", "operator", "large"])
async def test_bold_quote_recovery_rejects_rewording_ambiguity_code_and_large_sources(memory, text, quote):
    service, _ = memory
    raw = event(text)
    with pytest.raises(ValueError, match="INVALID_SOURCE_QUOTE"):
        service.storage.source(Evidence(event_id=raw.event_id, pointer="/payload/content", quote=quote),
                               {raw.event_id: raw})


async def test_derived_memory_persists_canonical_source_without_an_extra_model_call(memory):
    service, model = memory
    generate = model.generate

    async def omit_bold(request):
        response = await generate(request)
        if request.role == "memory_extract":
            for summary in response.payload["summaries"]:
                for citation in summary["evidence"]:
                    citation["quote"] = citation["quote"].replace("**", "")
        return response

    model.generate = omit_bold
    text = "**视界测量**: 处理时长是 **35分钟**。"
    receipt = service.submit(event(text))
    await service.flush(receipt)
    _, memories, _ = service.storage.snapshot()
    assert next(m for m in memories.values() if m.layer == "m2").sources[0].quote == text
    import json

    cached = json.loads(service.storage.job(receipt.event_id)["extraction"])
    assert cached["summaries"][0]["evidence"][0]["quote"] == text
    assert len([r for r in model.requests if r.role == "memory_extract"]) == 1


@pytest.mark.parametrize("role,recovers", [
    ("memory_query", True), ("memory_query", False), ("memory_rerank", False),
])
async def test_recall_truncation_respects_role_budget_without_changing_profiles_or_fusion(tmp_path, role, recovers):
    class Model(MemoryModel):
        def __init__(self, allowed_roles):
            super().__init__()
            self.allowed_roles = allowed_roles
            self.truncations = []

        async def generate(self, request):
            assert request.role in self.allowed_roles
            if request.role == role:
                self.truncations.append(request)
                if len(self.truncations) == 1 or not recovers:
                    self.requests.append(request)
                    raise ModelCallError("MODEL_RESPONSE_TRUNCATED", "Output limit", retryable=False)
            return await super().generate(request)

    base = Model({"memory_extract", "memory_verify", "memory_query"})
    ranker = Model({"memory_rerank"})
    service = ContextMemory(root_dir=tmp_path, model=base, rerank_model=ranker, embeddings=LocalEmbeddings())
    await service.start()
    try:
        await service.flush(service.submit(event("我住在北京。")))
        result = await service.recall(query("我住在哪里？"))
        model = base if role == "memory_query" else ranker
        if role == "memory_rerank":
            assert [r.max_output_tokens for r in model.truncations] == [32768]
        else:
            assert [r.max_output_tokens for r in model.truncations] == [4096, 8192]
            first, retry = model.truncations
            assert first.input_data == retry.input_data and first.output_schema == retry.output_schema
            assert 0 < retry.timeout_seconds <= first.timeout_seconds
        assert 14 < base.requests[-1].timeout_seconds <= 15
        assert 479 < ranker.requests[0].timeout_seconds <= 480
        assert result.m1 and result.m1[0].memory.value == "北京"
        if not recovers:
            code = "QUERY_ANALYSIS_FAILED" if role == "memory_query" else "RERANK_FAILED_FUSION_ORDER"
            assert code in result.degradations
            if role == "memory_rerank":
                assert [h.fusion_rank for h in result.m1] == sorted(h.fusion_rank for h in result.m1)
                assert all(h.relevance == "unverified" for h in result.m1)
        else:
            assert "RERANK_FAILED_FUSION_ORDER" not in result.degradations
    finally:
        await service.close()


async def test_recall_retry_uses_remaining_deadline_and_cancellation_is_not_retried(tmp_path):
    from karen.context.contracts import QueryAnalysis
    from karen.context.retrieval import Retriever

    class Model(MemoryModel):
        async def generate(self, request):
            self.requests.append(request)
            await asyncio.sleep(0.03)
            raise ModelCallError("MODEL_RESPONSE_TRUNCATED", "Output limit")

    model = Model()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    retriever = Retriever(service)
    with pytest.raises(TimeoutError):
        await retriever.call({"deadline": time.monotonic() + 1.55}, "memory_query",
                             "Return JSON", {}, QueryAnalysis)
    assert len(model.requests) == 2
    assert 0 < model.requests[1].timeout_seconds < model.requests[0].timeout_seconds
    task = asyncio.create_task(retriever.call({"deadline": time.monotonic() + 10}, "memory_query",
                                             "Return JSON", {}, QueryAnalysis))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(model.requests) == 3


async def test_memory_transport_cap_does_not_restart_a_truncated_background_job(tmp_path):
    class Model(MemoryModel):
        metadata = {"max_output_tokens": 8192}

        async def generate(self, request):
            self.requests.append(request)
            raise ModelCallError("MODEL_RESPONSE_TRUNCATED", "Output limit", retryable=True)

    model = Model()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        receipt = service.submit(event("我住在北京。"))
        with pytest.raises(MemoryFlushError):
            await service.flush(receipt)
        status = await service.write_status(receipt)
        assert status.derived == "failed" and status.attempts == 1
        assert status.error_code == "MODEL_RESPONSE_TRUNCATED" and len(model.requests) == 1
    finally:
        await service.close()


@pytest.mark.parametrize("text", ["此刻常驻何处？", "Where is my home base now?"])
@pytest.mark.parametrize("failure", ["MODEL_TIMEOUT", "MODEL_RESPONSE_TRUNCATED"])
async def test_failed_ranking_keeps_semantic_facts_and_version_boundaries(tmp_path, text, failure):
    class Model(MemoryModel):
        async def generate(self, request):
            if request.role == "memory_rerank":
                raise ModelCallError(failure, "forced stage failure")
            response = await super().generate(request)
            if request.role == "memory_query":
                response.payload.update(kind="facts", entities=[], needed_fact_keys=["常驻地点"])
            return response

    service = ContextMemory(root_dir=tmp_path, model=Model(), embeddings=LocalEmbeddings())
    await service.start()
    try:
        await service.flush(service.submit(event("我住在北京", request="before")))
        await service.flush(service.submit(event("我搬到上海并安顿下来了", request="after")))
        result = await service.recall(query(text))
        assert "RERANK_FAILED_FUSION_ORDER" in result.degradations
        current = [h for h in result.m1 if h.memory.state == "active"]
        assert [h.memory.value for h in current] == ["上海"]
        assert all(h.relevance == "unverified" and h.rerank_rank is None for h in result.m1)
        assert all(h.evidence_only for h in result.m1 if h.memory.state != "active")
        assert all(h.memory.sources for h in result.m1)
        assert result.history.status != "selected" and not result.related_request_ids
        assert len(encode(result.context()).encode()) <= 12 * 1024
    finally:
        await service.close()


async def test_time_collection_reaches_response_context_without_semantic_index(memory):
    service, model = memory
    now = datetime.now(UTC)
    async with service.foreground():
        service.submit(event("聊聊阅读", request="chat-a", occurred_at=now))
        service.submit(event("阅读建议", request="chat-a", kind="assistant_message", occurred_at=now))
        service.submit(event("我喜欢骑行", request="chat-b", occurred_at=now))
        service.submit(event("今天交流过什么", request="new-task", occurred_at=now))
        await service._queue.join()
        model.kind = "collection"
        model.time_range = TimeRange(start=now - timedelta(hours=1), end=now + timedelta(hours=1))
        result = await service.recall(query("今天交流过什么"))
        collection = result.context()["collection"]
        assert collection["total_matched"] == 2
        assert {item["user_input"] for item in collection["items"]} == {"聊聊阅读", "我喜欢骑行"}
        assert collection["complete"]


@pytest.mark.parametrize("text_length", [450, 1800])
async def test_rerank_accepts_larger_inputs_but_still_enforces_capacity(memory, text_length, monkeypatch):
    service, backend = memory
    # Retain the 48 KiB boundary fixture now that real defaults are higher.
    monkeypatch.setattr(service, "budgets", service.budgets.model_copy(update={"rerank_input_bytes": 48 * 1024}))
    for index in range(20):
        await service.flush(service.submit(event(
            f"Discussion {index}: " + "a" * text_length, request=f"discussion-{index}",
        )))
    result = await service.recall(query("Review our discussions"))
    request = [r for r in backend.requests if r.role == "memory_rerank"][-1]
    size = len(encode(request.input_data).encode())
    assert 0 < size <= service.budgets.rerank_input_bytes
    assert {ref for record in request.input_data["memories"] for ref in record["sources"]} == set(request.input_data["sources"])
    _, stored, _ = service.storage.snapshot()
    expanded = {**request.input_data, "memories": [
        stored[m["memory_id"]].ranking_context() for m in request.input_data["memories"]
    ]}
    expanded.pop("sources")
    assert size < len(encode(expanded).encode())
    if text_length == 450:
        assert len(request.input_data["primary_ids"]) == 20
        assert "RERANK_INPUT_BUDGET_LIMIT" not in result.degradations
    else:
        assert len(request.input_data["primary_ids"]) < 20
        assert "RERANK_INPUT_BUDGET_LIMIT" in result.degradations


@pytest.mark.parametrize("count", [28, 51])
async def test_time_collection_preserves_previews_without_semantic_reranking(memory, count):
    service, model = memory
    now = datetime.now(UTC)
    async with service.foreground():
        for index in range(count):
            service.submit(event("交流内容" * 100, request=f"chat-{index}", occurred_at=now))
        await service._queue.join()
        model.kind = "collection"
        model.time_range = TimeRange(start=now - timedelta(hours=1), end=now + timedelta(hours=1))
        model.requests.clear()
        result = await service.recall(query("今天交流过什么"))
        assert [request.role for request in model.requests] == ["memory_query"]
        assert result.collection["total_matched"] == count
        assert result.collection["returned_count"] == min(count, 50)
        assert result.collection["complete"]
        assert result.collection["display_complete"] is (count <= 50)
        assert len(encode(result.context()).encode()) > 12 * 1024
        assert ("COLLECTION_PREVIEW_LIMIT" in result.degradations) is (count > 50)


@pytest.mark.parametrize("needs_history", [False, True])
async def test_rerank_projects_only_nondefault_query_analysis(memory, monkeypatch, needs_history):
    service, model = memory
    original = model.generate

    async def generate(request):
        response = await original(request)
        if request.role == "memory_query":
            response.payload.update(recall_reason="Explain only the lookup")
            if needs_history:
                response.payload.update(
                    search_text="北京",
                    kind="detail",
                    dialogue_dependency="needed",
                    requires_task_selection=True,
                    time_mode="known_at",
                    at="2026-02-03T04:05:06Z",
                )
        return response

    monkeypatch.setattr(model, "generate", generate)
    await service.flush(service.submit(event(
        "我住在北京", occurred_at=datetime(2026, 2, 1, tzinfo=UTC),
    )))
    await service.recall(query("我住在哪里？"))
    request = next(r for r in model.requests if r.role == "memory_rerank")
    expected = {"needed_fact_keys": ["profile.residence.city"]}
    if needs_history:
        expected.update(
            search_text="北京",
            kind="detail",
            dialogue_dependency="needed",
            requires_task_selection=True,
            time_mode="known_at",
            at="2026-02-03T04:05:06Z",
        )
    assert request.input_data["analysis"] == expected
    assert request.input_data["query"] == "我住在哪里？"


async def test_ranking_projection_shares_evidence_without_merging_facts(memory):
    from karen.context.retrieval import ranking_records

    service, _ = memory
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    original = next(m for m in stored.values() if m.layer == "m1")
    # Distinct fact identities may share evidence without being collapsed.
    records = {
        str(i): original.model_copy(update={
            "memory_id": str(i), "text": "我住在北京", "value": "我住在北京",
            "state": "active" if i else "superseded",
            "supersedes": ["0"] if i == 1 else [],
        }) for i in range(12)
    }
    before = encode([m.ranking_context() for m in records.values()])
    compact, sources = ranking_records(records, records)
    assert len(compact) == len(records) and len(sources) == 1
    assert len(encode({"memories": compact, "sources": sources}).encode()) < len(before.encode()) * .6
    assert {r["memory_id"] for r in compact} == set(records)
    assert compact[0]["state"] == "superseded"
    successor = next(r for r in compact if r["memory_id"] == "1")
    assert successor["supersedes"] == ["0"]
    for record in compact:
        assert {"value", "text", "scope", "event_kind", "sources_complete", "text_truncated"}.isdisjoint(record)
        assert sources[record["text_source"]]["quote"] == "我住在北京"
        assert sources[record["sources"][0]]["source_role"] == "user"
        assert "recorded_at" in record and "verification_state" in record
    assert all("pointer" not in source and "relative_file" not in source for source in sources.values())
    # Projection must not mutate storage or strip the evidence used after ranking.
    assert original.context()["sources"][0]["pointer"]
    assert original.context()["sources"][0]["relative_file"]
    assert records["0"].value == records["0"].text == "我住在北京"


async def test_ranking_projection_preserves_source_roles_and_truncation(memory):
    from karen.context.retrieval import ranking_records

    service, _ = memory
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    original = next(m for m in stored.values() if m.layer == "m1")
    user = original.sources[0].model_copy(update={"sequence": None})
    assistant = user.model_copy(update={"source_role": "assistant", "storage_state": "failed", "sequence": 12})
    long_source = user.model_copy(update={"quote": "用户的长说明" * 400})
    records = {
        "user": original.model_copy(update={"memory_id": "user", "sources": [user]}),
        "assistant": original.model_copy(update={"memory_id": "assistant", "sources": [assistant]}),
        "long": original.model_copy(update={"memory_id": "long", "sources": [long_source]}),
        "empty_value": original.model_copy(update={"memory_id": "empty_value", "value": [], "sources": [user]}),
    }
    compact, sources = ranking_records(records, records)
    by_id = {r["memory_id"]: r for r in compact}
    assert len(sources) == 3
    assert by_id["empty_value"]["value"] == []
    user_evidence = sources[by_id["user"]["sources"][0]]
    assert user_evidence["source_role"] == "user"
    assert {"storage_state", "quote_truncated", "sequence"}.isdisjoint(user_evidence)
    assert by_id["user"]["fact_key"] == original.fact_key
    assistant_evidence = sources[by_id["assistant"]["sources"][0]]
    assert assistant_evidence["source_role"] == "assistant"
    assert assistant_evidence["storage_state"] == "failed"
    assert assistant_evidence["sequence"] == 12
    assert sources[by_id["long"]["sources"][0]]["quote_truncated"] is True
    assert "text" in by_id["long"]  # Truncated evidence does not replace a summary.


@pytest.mark.parametrize('remaining,expected_limit', [(600, 480), (20, 18.5)])
async def test_rerank_uses_full_output_budget_but_respects_outer_deadline(tmp_path, remaining, expected_limit):
    from karen.context.contracts import Ranking
    from karen.context.retrieval import Retriever

    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    response = await Retriever(service).call(
        {'deadline': time.monotonic() + remaining}, 'memory_rerank', 'Rank the inputs',
        {'history_candidates': [], 'primary_ids': []}, Ranking,
    )
    request = model.requests[-1]
    assert response.ranking == []
    assert request.max_output_tokens == 32768
    assert expected_limit - 0.5 < request.timeout_seconds <= expected_limit


@pytest.mark.parametrize('recovers', [True, False])
async def test_history_selection_repairs_invalid_ids_once_and_never_accepts_them(memory, recovers):
    service, model = memory
    await service.flush(service.submit(event('需要回顾的原始方案。', request='original-task')))
    model.dependency, model.history_status = 'needed', 'selected'
    original = model.generate
    calls = []

    async def generate(request):
        response = await original(request)
        if request.role == 'memory_rerank':
            calls.append(request)
            if len(calls) == 1 or not recovers:
                response.payload['selected_event_ids'] = ['unprovided-event']
        return response

    model.generate = generate
    result = await service.recall(query('继续之前的方案'))
    assert len(calls) == 2
    assert calls[0].input_data == calls[1].input_data
    assert calls[1].timeout_seconds <= calls[0].timeout_seconds
    assert all(m['event_id'] != 'unprovided-event' for m in result.history.messages)
    assert (result.history.status == 'selected') is recovers
    assert ('RERANK_FAILED_FUSION_ORDER' in result.degradations) is not recovers


async def test_retrieved_old_sources_precede_a_full_recent_history_window(memory, monkeypatch):
    service, model = memory
    receipt = service.submit(event('原始方案的完整结果。', request='old-task'))
    await service.flush(receipt)
    recent = [event(f'无关消息 {i}', request=f'recent-{i}') for i in range(24)]

    async def full_recent(*args):
        return recent

    monkeypatch.setattr(service, 'recent', full_recent)
    model.dependency, model.history_status = 'needed', 'selected'
    result = await service.recall(query('继续原始方案'))
    request = next(r for r in model.requests if r.role == 'memory_rerank')
    anchors = request.input_data['history_candidates']
    assert anchors[0]['event_id'] == receipt.event_id
    assert len(anchors) == 24
    assert any(m['event_id'] == receipt.event_id for m in result.history.messages)


async def test_verify_receives_only_cited_events_and_keeps_source_context(memory, monkeypatch):
    service, model = memory
    await service.flush(service.submit(event("我长期住在北京", request="original")))
    unrelated = service.submit(event("无关任务参数。" * 300), raw_only=True)
    context = event("你说的旧地址是北京吗？", kind="assistant_message")
    cited = service.submit(context, raw_only=True)
    original = model.generate

    async def generate(request):
        response = await original(request)
        if request.role == "memory_extract":
            for fact in response.payload["facts"]:
                fact["evidence"][0]["quote"] = "我已经从北京搬到上海了"
                fact["evidence"].append({
                    "event_id": cited.event_id,
                    "pointer": "/payload/content",
                    "quote": context.payload["content"],
                })
        return response

    monkeypatch.setattr(model, "generate", generate)
    text = "不是计划，我已经从北京搬到上海了，旧地址不再使用。"
    current = service.submit(event(text))
    await service.flush(current)

    extraction = [r.input_data for r in model.requests if r.role == "memory_extract"][-1]
    verification = [r.input_data for r in model.requests if r.role == "memory_verify"][-1]
    assert {e["event_id"] for e in extraction["events"]} == {
        unrelated.event_id, cited.event_id, current.event_id,
    }
    assert {e["event_id"]: e["payload"]["content"] for e in verification["events"]} == {
        current.event_id: text,
        cited.event_id: context.payload["content"],
    }
    assert {e["timezone"] for e in verification["events"]} == {"Asia/Shanghai"}
    assert [old["value"] for old in verification["existing"]] == ["北京"]
    verify_request = [r for r in model.requests if r.role == "memory_verify"][-1]
    assert "preference_history" not in verify_request.task_instruction
    _, stored, _ = service.storage.snapshot()
    active = next(m for m in stored.values() if m.layer == "m1" and m.state == "active")
    assert active.value == "上海"
    assert {source.event_id for source in active.sources} == {current.event_id, cited.event_id}


async def test_structured_evidence_persists_and_recalls_original_type(memory):
    service, model = memory
    generate = model.generate

    async def cite_structured_value(request):
        response = await generate(request)
        if request.role == "memory_extract":
            for summary in response.payload["facts"] + response.payload["summaries"]:
                pointer = "/payload/settings/city" if "fact_key" in summary else "/payload/settings"
                summary["evidence"] = [
                    {**citation, "pointer": pointer, "quote": "北京" if "fact_key" in summary else None}
                    for citation in summary["evidence"]
                ]
        return response

    model.generate = cite_structured_value
    raw = event("北京设备配置已保存。")
    raw = raw.model_copy(update={
        "payload": {**raw.payload, "settings": {"limit": 12, "enabled": False, "filters": [], "name": None, "city": "北京"}},
    })
    receipt = service.submit(raw)
    await service.flush(receipt)
    _, records, _ = service.storage.snapshot()
    source = next(m for m in records.values() if m.layer == "m2").sources[0]
    assert source.quote is None
    assert next(m for m in records.values() if m.layer == "m1").sources[0].quote == "北京"
    details = await service.search_details(DetailQuery(text="", sources=[source]))
    assert details.status == "complete"
    assert details.hits[0].text == '{"city":"北京","enabled":false,"filters":[],"limit":12,"name":null}'
    assert not details.hits[0].truncated
    assert len([r for r in model.requests if r.role == "memory_extract"]) == 1


@pytest.mark.parametrize("pointer,quote,code", [
    ("/payload/items/-1", None, "INVALID_SOURCE_POINTER"),
    ("/payload/items/01", None, "INVALID_SOURCE_POINTER"),
    ("/payload/items/0", "12", "SOURCE_VALUE_REQUIRES_NULL_QUOTE"),
    ("/payload/content", None, "SOURCE_TEXT_REQUIRES_QUOTE"),
    ("/payload/large", None, "SOURCE_VALUE_TOO_LARGE"),
    ("/payload/bad~2key", None, "INVALID_SOURCE_POINTER"),
])
async def test_source_rejects_invalid_structured_references(memory, pointer, quote, code):
    service, _ = memory
    raw = event("设备").model_copy(update={
        "payload": {"content": "设备", "items": [12], "large": ["x" * 2500], "bad~2key": 1},
    })
    with pytest.raises(ValueError, match=code):
        service.storage.source(Evidence(event_id=raw.event_id, pointer=pointer, quote=quote), {raw.event_id: raw})


async def test_repeated_choices_learn_a_source_backed_default(memory, monkeypatch):
    service, model = memory
    generate = model.generate

    async def learn(request):
        response = await generate(request)
        data = request.input_data
        if request.role == "memory_extract" and "new_event_id" in data:
            current = next(e for e in data["events"] if e["event_id"] == data["new_event_id"])
            if current["event_type"] == "user_message":
                response.payload["facts"] = [{
                    "candidate_id": "layout",
                    "fact_key": "preference.research.layout",
                    "value": "comparison table",
                    "text": "技术调研默认使用对照表",
                    "inferred_preference": True,
                    "evidence": response.payload["summaries"][0]["evidence"],
                }]
        if request.role == "memory_verify":
            assert "preference_history" in request.task_instruction
            history = data["preference_history"]
            assert len(history) == 1
            old = history[0]
            response.payload["decisions"][0]["supporting_choices"] = [{
                "event_id": old["event_id"], "pointer": "/payload/content",
                "quote": old["payload"]["content"],
            }]
        return response

    monkeypatch.setattr(model, "generate", learn)
    first = service.submit(event("这份技术调研用对照表", request="first"))
    await service.flush(first)
    echo = service.submit(event("这份技术调研用对照表", request="echo", kind="assistant_message"))
    await service.flush(echo)
    assert not (await service.recall(query("做一份技术调研"))).m1

    second = service.submit(event("另一份技术调研也用对照表", request="second"))
    await service.flush(second)
    result = await service.recall(query("做一份技术调研"))
    learned, = [hit.memory for hit in result.m1 if not hit.evidence_only]
    assert learned.value == "comparison table"
    assert learned.assertion_type == "inferred"
    assert {s.event_id for s in learned.sources} == {first.event_id, second.event_id}


async def test_memory_budgets_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("KAREN_MEMORY_DETAIL_MAX_EVENTS", "1")
    monkeypatch.setenv("KAREN_MEMORY_DETAIL_MAX_SOURCES", "1")
    monkeypatch.setenv("KAREN_MEMORY_DETAIL_MAX_TASKS", "1")
    monkeypatch.setenv("KAREN_MEMORY_CONTEXT_BYTES", "1800")
    model = MemoryModel()
    model.kind = "detail"
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        for request in ("first", "second", "third"):
            for number in range(2):
                receipt = service.submit(event(f"保存报告 /tmp/{request}-{number}.md", request=request))
                await service.flush(receipt)
        details = await service.search_details(DetailQuery(text="报告", request_id="first"))
        assert details.status == "partial"
        assert details.scanned_events == 1
        result = await service.recall(query("保存过哪些报告"))
        assert {"DETAIL_SOURCE_BUDGET_LIMIT", "DETAIL_SCOPE_BUDGET_LIMIT"} <= set(
            result.degradations
        )
        assert "CONTEXT_BUDGET_LIMIT" in result.degradations
        assert len(encode(result.context()).encode()) <= 1800
    finally:
        await service.close()


async def test_recall_and_rerank_candidate_counts_are_configurable(tmp_path, monkeypatch):
    monkeypatch.setenv("KAREN_MEMORY_VECTOR_CANDIDATES_PER_LAYER", "1")
    monkeypatch.setenv("KAREN_MEMORY_BM25_CANDIDATES_PER_LAYER", "1")
    monkeypatch.setenv("KAREN_MEMORY_RERANK_CANDIDATES_PER_LAYER", "1")
    monkeypatch.setenv("KAREN_MEMORY_RERANK_INPUT_BYTES", "4096")
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        for number in range(4):
            receipt = service.submit(event(f"整理报告 {number}", request=f"report-{number}"))
            await service.flush(receipt)
        result = await service.recall(query("整理报告"))
        request = next(r for r in model.requests if r.role == "memory_rerank")
        assert len(request.input_data["primary_ids"]) == 1
        assert len(encode(request.input_data).encode()) <= 4096
        assert len(result.m2) == 1
    finally:
        await service.close()


async def test_batch_restores_exact_metadata_quotes_without_model_repair(memory, monkeypatch):
    service, model = memory
    pointers_by_kind = {
        "goal_created": (
            ("/payload/inputs/a_share_trade_date", "2026-12-01", "assistant"),
            ("/payload/inputs/us_market_session_date", "2026-11-30", "assistant"),
            ("/payload/inputs/local_datetime", "2026-12-01T10:00:11+08:00", "assistant"),
        ),
        "task_result": (("/payload/execution_status", "COMPLETED", "tool"),),
    }
    original = model.generate

    async def generate(request):
        response = await original(request)
        if request.role != "memory_extract" or "new_event_ids" not in request.input_data:
            return response
        events = {item["event_id"]: item for item in request.input_data["events"]}
        for entry in response.payload["events"]:
            kind = events[entry["event_id"]]["event_type"]
            if kind in pointers_by_kind:
                entry["summaries"] = [{
                    "text": f"Recorded {kind} metadata",
                    "event_kind": "statement",
                    "evidence": [{
                        "event_id": entry["event_id"], "pointer": pointer,
                        "quote": quote if "validation_error" in request.input_data else None,
                    } for pointer, quote, _ in pointers_by_kind[kind]],
                }]
        return response

    monkeypatch.setattr(model, "generate", generate)
    source_events = [
        event("请分析不同市场走势。"),
        event("", kind="goal_created").model_copy(update={"payload": {
            "inputs": {
                "a_share_trade_date": "2026-12-01", "us_market_session_date": "2026-11-30",
                "local_datetime": "2026-12-01T10:00:11+08:00",
            },
        }}),
        event("", kind="task_result").model_copy(update={"payload": {
            "execution_status": "COMPLETED",
        }}),
    ]
    for raw in source_events:
        service.submit(raw, deferred=True)
    service.finish_request("conversation", "task-1")
    await service.flush()

    requests = [req for req in model.requests if req.role == "memory_extract"]
    assert len(requests) == 1
    assert set(requests[0].input_data["new_event_ids"]) == {raw.event_id for raw in source_events}
    assert not any(req.role == "memory_verify" for req in model.requests)
    _, memories, _ = service.storage.snapshot()
    assert not any(record.layer == "m1" for record in memories.values())
    for raw in source_events[1:]:
        for pointer, quote, role in pointers_by_kind[raw.event_type]:
            source = next(
                ref for record in memories.values() if record.layer == "m2"
                for ref in record.sources if ref.event_id == raw.event_id and ref.pointer == pointer
            )
            assert (source.quote, source.source_role) == (quote, role)
            detail = await service.search_details(DetailQuery(text="", sources=[source]))
            assert detail.hits[0].text == quote


@pytest.mark.parametrize(("kind", "payload", "pointer", "quote", "fact", "code"), [
    ("task_result", {"execution_status": "COMPLETED"}, "/payload/missing", None, False,
     "INVALID_SOURCE_POINTER"),
    ("task_result", {"execution_status": "COMPLETED"}, "/payload/execution_status", "FAILED",
     False, "INVALID_SOURCE_QUOTE"),
    ("task_result", {"execution_status": "COMPLETED"}, "/payload/execution_status", None, True,
     "SOURCE_TEXT_REQUIRES_QUOTE"),
    ("task_result", {"outputs": "x" * 11997, "execution_status": "COMPLETED"},
     "/payload/execution_status", None, False, "SOURCE_VALUE_NOT_FULLY_VISIBLE"),
    ("goal_created", {"inputs": {"a_share_trade_date": "2026-02-30"}},
     "/payload/inputs/a_share_trade_date", None, False, "SOURCE_TEXT_REQUIRES_QUOTE"),
    ("user_message", {"content": "COMPLETED"}, "/payload/content", None, False,
     "SOURCE_TEXT_REQUIRES_QUOTE"),
    ("goal_created", {"inputs": {"local_datetime": "2026-12-01T10:00:11"}},
     "/payload/inputs/local_datetime", None, False, "SOURCE_TEXT_REQUIRES_QUOTE"),
    ("goal_created", {"inputs": {"unspecified_date": "2026-12-01"}},
     "/payload/inputs/unspecified_date", None, False, "SOURCE_TEXT_REQUIRES_QUOTE"),
])
async def test_metadata_quote_recovery_preserves_evidence_boundary(memory, kind, payload, pointer, quote, fact, code):
    from karen.context.contracts import Extraction

    service, _ = memory
    raw = event("", kind=kind).model_copy(update={"payload": payload})
    evidence = [{"event_id": raw.event_id, "pointer": pointer, "quote": quote}]
    candidate = {"text": "Extracted value", "evidence": evidence}
    extraction = Extraction.model_validate(
        {"facts": [{**candidate, "candidate_id": "metadata", "fact_key": "test.metadata", "value": "COMPLETED"}]}
        if fact else {"summaries": [{**candidate, "event_kind": "statement"}]}
    )
    with pytest.raises(ValueError, match=code):
        await service._extractor.check_extraction(extraction, raw, {raw.event_id: raw})


async def test_expanded_rerank_budget_keeps_key_candidate_at_tail(memory, monkeypatch):
    """Same fused input: the larger byte budget avoids a pre-model drop."""
    import time

    from dynamic_graph.models.client import ModelResponse

    from karen.context.contracts import QueryAnalysis
    from karen.context.retrieval import Retriever

    service, backend = memory
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    origin = next(record for record in stored.values() if record.layer == "m1")
    given = {}
    for index in range(28):
        memory_id = f"record-{index:02d}"
        narrative = f"条目{index} " + "记录仅用于内部参考，不是任何行动约束。" * 42
        given[memory_id] = origin.model_copy(update={"memory_id": memory_id, "text": narrative})
    wanted = list(given)[-1]
    seen = []

    async def rank(request):
        ids = request.input_data["primary_ids"]
        seen.append((set(ids), len(encode(request.input_data).encode())))
        return ModelResponse({"ranking": [{"memory_id": mid, "relevance": "relevant"} for mid in ids]})

    monkeypatch.setattr(backend, "generate", rank)
    for maximum in (48, 128):
        monkeypatch.setattr(service, "budgets", service.budgets.model_copy(
            update={"rerank_input_bytes": maximum * 1024},
        ))
        await Retriever(service).rank({
            "primary": list(given), "analysis": QueryAnalysis(search_text="核对最后一项"),
            "degraded": [], "anchors": [], "bundles": {mid: [mid] for mid in given},
            "memories": given, "query": query("核对最后一项"), "deadline": time.monotonic() + 10,
        })
    (old, old_size), (new, new_size) = seen
    assert old_size <= 48 * 1024 < new_size <= 128 * 1024
    assert wanted not in old and wanted in new and new == set(given)
