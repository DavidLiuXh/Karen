"""Replay malformed responses and verify recall decisions at the public boundary."""

import asyncio
from datetime import UTC, datetime

import pytest
from dynamic_graph import FakeModelClient, ModelCallError
from pydantic import ValidationError
from test_context import LocalEmbeddings, MemoryModel, event, query

from karen.context import ContextMemory, RecallQuery
from karen.context.contracts import QueryAnalysis
from karen.observability import Observer
from karen.observability.viewer import TraceStore

WEATHER_QUERY = "今天傍晚北京有大风，帮我看一下明天北京的天气情况，特别是是否还有大风"
MISSING_AT_RESPONSE = {
    "search_text": "明天北京的天气情况，特别是是否还有大风",
    "entities": ["北京"],
    "needed_fact_keys": [],
    "time_mode": "effective_at",
    "time_range": {
        "start": "2026-10-04T00:00:00+08:00",
        "end": "2026-10-05T00:00:00+08:00",
    },
    "dialogue_dependency": "none",
    "kind": "relevance",
}


@pytest.mark.parametrize("mode", ["effective_at", "known_at"])
def test_historical_time_reference_is_explicit_and_not_inferred_from_range(mode):
    with pytest.raises(ValidationError) as caught:
        QueryAnalysis.model_validate({**MISSING_AT_RESPONSE, "time_mode": mode})
    assert caught.value.errors()[0]["type"] == "time_reference_required"
    assert caught.value.errors()[0]["ctx"]["time_mode"] == mode
    instant = datetime(2026, 10, 4, tzinfo=UTC)
    valid = QueryAnalysis.model_validate({**MISSING_AT_RESPONSE, "time_mode": mode, "at": instant})
    assert valid.at == instant
    assert valid.time_range.start.isoformat() == "2026-10-04T00:00:00+08:00"


async def test_recorded_missing_at_response_falls_back_with_visible_validation_reason(tmp_path):
    observer = Observer(tmp_path / "observability")
    await observer.start()
    service = ContextMemory(
        root_dir=tmp_path / "context",
        model=FakeModelClient([MISSING_AT_RESPONSE]),
        embeddings=LocalEmbeddings(),
        observer=observer,
    )
    await service.start()
    trace = "a" * 32
    try:
        with observer.span("turn", trace_id=trace, request_id="weather"):
            result = await service.recall(
                RecallQuery(
                    text=WEATHER_QUERY,
                    timezone="Asia/Shanghai",
                    current_time_utc=datetime(2026, 10, 3, 13, 15, tzinfo=UTC),
                    conversation_id="conversation",
                    request_id="weather",
                )
            )
        assert result.status == "degraded"
        assert result.degradations == ["QUERY_ANALYSIS_FAILED"]
        assert result.query_time_basis["mode"] == "unspecified"
        assert result.query_time_basis["at"] is None
        assert result.history.messages == []
    finally:
        await service.close()
        await observer.close()
    detail = TraceStore(observer.root_dir).trace(trace)
    failure = next(e for e in detail["events"] if e["event_type"] == "memory.degraded")
    assert failure["stage"] == "memory.recall.analyze"
    assert failure["status"] == "degraded"
    assert failure["data"]["error_code"] == "MODEL_RESPONSE_VALIDATION_FAILED"
    issue = failure["data"]["validation_errors"][0]
    assert issue["type"] == "time_reference_required"
    assert issue["field"] == "at" and issue["time_mode"] == "effective_at"
    assert "time_range 不能替代 at" in issue["reason"]
    assert TraceStore(observer.root_dir).tasks()["tasks"][0]["degraded"]


@pytest.mark.parametrize(
    "response,expected_error,validation_type",
    [
        (
            {"search_text": "weather", "time_mode": "known_at", "at": "2026-10-03T10:00:00"},
            "MODEL_RESPONSE_VALIDATION_FAILED",
            "at_timezone_required",
        ),
        (
            {"search_text": "", "entities": ["private-input"]},
            "MODEL_RESPONSE_VALIDATION_FAILED",
            "string_too_short",
        ),
        (ModelCallError("MODEL_UNAVAILABLE", "private-input"), "MODEL_UNAVAILABLE", None),
        (TimeoutError("private-input"), "RECALL_TIMEOUT", None),
        (ValueError({"detail": "private-input"}), "ValueError", None),
    ],
)
async def test_degradation_records_safe_specific_causes(
    tmp_path, response, expected_error, validation_type
):
    observer = Observer(tmp_path / "observability")
    await observer.start()
    service = ContextMemory(
        root_dir=tmp_path / "context",
        model=FakeModelClient([response]),
        embeddings=LocalEmbeddings(),
        observer=observer,
    )
    await service.start()
    trace = "b" * 32
    try:
        with observer.span("turn", trace_id=trace):
            result = await service.recall(query("天气"))
        assert result.degradations == ["QUERY_ANALYSIS_FAILED"]
    finally:
        await service.close()
        await observer.close()
    detail = TraceStore(observer.root_dir).trace(trace)
    failure = next(e["data"] for e in detail["events"] if e["event_type"] == "memory.degraded")
    assert failure["error_code"] == expected_error
    if validation_type:
        assert failure["validation_errors"][0]["type"] == validation_type
    assert "private-input" not in str(failure)


class DecisionModel(MemoryModel):
    async def generate(self, request):
        if request.role == "memory_rerank":
            # Preserve the backend decisions through the real retrieval/assembly path.
            self.requests.append(request)
            from dynamic_graph import ModelResponse

            reviewing = "上次" in request.input_data["query"]
            return ModelResponse(
                {
                    "ranking": [
                        {
                            "memory_id": mid,
                            "relevance": "relevant" if reviewing else "irrelevant",
                            "reason": "用于回顾旧澄清"
                            if reviewing
                            else "没有补充当前请求所需的信息",
                        }
                        for mid in request.input_data["primary_ids"]
                    ],
                    "history_status": "none",
                }
            )
        return await super().generate(request)


async def test_redundant_clarification_is_excluded_but_can_be_recalled_for_review(tmp_path):
    model = DecisionModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        receipt = service.submit(
            event(
                "‘北否’指哪个地点？‘明天’是哪一天？",
                kind="assistant_message",
                request="old-weather",
            )
        )
        await service.flush(receipt)
        current = RecallQuery(
            text=WEATHER_QUERY,
            timezone="Asia/Shanghai",
            conversation_id="conversation",
            request_id="new-weather",
            current_task_messages=[{"role": "user", "content": "地点是北京，日期是2026-10-04"}],
        )
        result = await service.recall(current)
        assert result.status == "empty" and result.m2 == []
        ranked_request = next(r for r in model.requests if r.role == "memory_rerank")
        assert ranked_request.input_data["primary_ids"]
        assert ranked_request.input_data["current_request_id"] == "new-weather"
        assert ranked_request.input_data["current_task_messages"] == current.current_task_messages
        assert all(m["request_id"] == "old-weather" for m in ranked_request.input_data["memories"])
        reviewed = await service.recall(query("上次你提出了哪些澄清问题"))
        assert reviewed.status == "ok" and reviewed.m2
        assert any("北否" in hit.memory.text for hit in reviewed.m2)
    finally:
        await service.close()


async def test_rerank_failure_reports_reason_and_preserves_unverified_fusion_order(tmp_path):
    observer = Observer(tmp_path / "observability")
    await observer.start()
    model = MemoryModel()
    service = ContextMemory(
        root_dir=tmp_path / "context", model=model, embeddings=LocalEmbeddings(), observer=observer
    )
    await service.start()
    trace = "c" * 32
    try:
        await service.flush(service.submit(event("我住在北京")))
        model.fail_rank = True
        with observer.span("turn", trace_id=trace):
            result = await service.recall(query("我住在哪里"))
        assert result.m1 and all(
            h.relevance == "unverified" and h.rerank_rank is None for h in result.m1
        )
        assert [h.fusion_rank for h in result.m1] == sorted(h.fusion_rank for h in result.m1)
    finally:
        await service.close()
        await observer.close()
    failures = [
        e
        for e in TraceStore(observer.root_dir).trace(trace)["events"]
        if e["event_type"] == "memory.degraded"
    ]
    assert failures[0]["data"]["code"] == "RERANK_FAILED_FUSION_ORDER"
    assert failures[0]["data"]["error_code"] == "RERANK_OFFLINE"


async def test_cancelled_query_propagates_without_becoming_a_degradation(tmp_path):
    started = asyncio.Event()

    class WaitingModel:
        async def generate(self, request):
            started.set()
            await asyncio.Event().wait()

    service = ContextMemory(root_dir=tmp_path, model=WaitingModel(), embeddings=LocalEmbeddings())
    await service.start()
    try:
        task = asyncio.create_task(service.recall(query("天气")))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        await service.close()


async def test_invalid_rerank_ids_are_reported_as_validation_failure(tmp_path):
    observer = Observer(tmp_path / "observability")
    await observer.start()

    class InvalidRankingModel(MemoryModel):
        async def generate(self, request):
            if request.role == "memory_rerank":
                from dynamic_graph import ModelResponse

                return ModelResponse(
                    {
                        "ranking": [
                            {
                                "memory_id": "private-input",
                                "relevance": "relevant",
                                "reason": "wrong id",
                            }
                        ]
                    }
                )
            return await super().generate(request)

    service = ContextMemory(
        root_dir=tmp_path / "context",
        model=InvalidRankingModel(),
        embeddings=LocalEmbeddings(),
        observer=observer,
    )
    await service.start()
    trace = "d" * 32
    try:
        await service.flush(service.submit(event("我住在北京")))
        with observer.span("turn", trace_id=trace):
            result = await service.recall(query("我住在哪里"))
        assert result.degradations == ["RERANK_FAILED_FUSION_ORDER"]
        assert result.m1 and all(h.relevance == "unverified" for h in result.m1)
    finally:
        await service.close()
        await observer.close()
    failure = next(
        e["data"]
        for e in TraceStore(observer.root_dir).trace(trace)["events"]
        if e["event_type"] == "memory.degraded"
    )
    assert failure["error_code"] == "INVALID_RERANK_IDS"
    assert "private-input" not in str(failure)


@pytest.mark.parametrize("dependency,messages", [
    ("none", []),
    ("current_task", [{"role": "user", "content": "只需公开信息，时间和地点已经给出。"}]),
])
async def test_query_can_skip_all_memory_reads_when_current_context_is_sufficient(
    tmp_path, dependency, messages, monkeypatch,
):
    model = FakeModelClient([{
        "search_text": "公开资料查询", "recall_needed": False,
        "recall_reason": "条件已齐全，只需外部资料", "dialogue_dependency": dependency,
    }])
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    try:
        def unexpected(*args, **kwargs):
            raise AssertionError("Skipping recall must not read the index or embed candidates")

        monkeypatch.setattr(service.storage, "retrieval_snapshot", unexpected)
        monkeypatch.setattr(service, "embed", unexpected)
        current = query("查阅公开资料").model_copy(update={"current_task_messages": messages})
        result = await service.recall(current)
        assert result.status == "empty" and not result.degradations
        assert result.coverage["recall_needed"] is False
        assert result.coverage["recall_reason"] == "条件已齐全，只需外部资料"
        assert result.history.status == "none" and result.m1 == result.m2 == result.details == []
        assert len(model.requests) == 1
    finally:
        await service.close()


@pytest.mark.parametrize("scope", [
    {"kind": "facts"}, {"kind": "detail"}, {"kind": "collection"},
    {"dialogue_dependency": "needed"}, {"needed_fact_keys": ["preferences"]},
    {"time_mode": "timeline"},
])
def test_skip_decision_cannot_discard_explicit_memory_requirements(scope):
    with pytest.raises(ValidationError) as error:
        QueryAnalysis.model_validate({"search_text": "background", "recall_needed": False, **scope})
    assert error.value.errors()[0]["type"] == "recall_scope_conflict"


async def test_query_searches_for_missing_information_instead_of_the_whole_task(tmp_path):
    class ScopedModel(MemoryModel):
        async def generate(self, request):
            if request.role == "memory_query":
                self.requests.append(request)
                from dynamic_graph import ModelResponse

                return ModelResponse({
                    "recall_needed": True, "recall_reason": "需要用户偏好的运动类型",
                    "search_text": "用户偏好的运动类型", "needed_fact_keys": ["运动偏好"],
                })
            return await super().generate(request)

    embeddings = LocalEmbeddings()
    service = ContextMemory(root_dir=tmp_path, model=ScopedModel(), embeddings=embeddings)
    await service.start()
    try:
        await service.flush(service.submit(event("我喜欢摄影")))
        calls = []
        original = service.embed

        async def track(texts, **kwargs):
            calls.extend(texts)
            return await original(texts, **kwargs)

        service.embed = track
        result = await service.recall(query("按我的运动喜好推荐活动，并生成一个HTML页面"))
        assert calls == ["用户偏好的运动类型"]
        assert result.coverage["search_text"] == "用户偏好的运动类型"
        assert result.m1 or result.m2  # Semantic hints must not become exact-key filters.
    finally:
        await service.close()


async def test_invalid_skip_decision_falls_back_to_recall_with_degradation(tmp_path):
    service = ContextMemory(
        root_dir=tmp_path, embeddings=LocalEmbeddings(),
        model=FakeModelClient([{
            "search_text": "个人偏好", "recall_needed": False, "kind": "facts",
        }]),
    )
    await service.start()
    try:
        result = await service.recall(query("个人偏好"))
        assert result.status == "degraded"
        assert result.coverage["recall_needed"] is True
        assert "QUERY_ANALYSIS_FAILED" in result.degradations
    finally:
        await service.close()


@pytest.mark.parametrize("with_date", [False, True])
async def test_discussion_review_recovers_distinct_originals_after_restart(tmp_path, with_date):
    from dynamic_graph import ModelResponse

    class TopicModel(MemoryModel):
        def extract_event(self, source):
            output = super().extract_event(source)
            for summary in output["summaries"]:
                summary["text"] = summary["text"].replace("Rfat", "Raft")
            return output

        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "memory_query":
                response.payload["entities"] = ["Raft"]
            return response

    model = TopicModel()
    model.kind = "collection"  # The exact misclassification from the user test.
    model.time_mode = "unspecified"
    def service():
        return ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    writer = service()
    await writer.start()
    try:
        seeds = [
            ("Raft 选举超时怎么设？", "应随机化超时。", "e1", None, 15),
            ("Rfat 的日志冲突怎么解决？", "从匹配的位置重放。", "e2", None, 16),
            ("Raft 快照何时生成？", "日志积累后可以截断。", "e3", None, 16),
            ("Raft 选举超时怎么设？", "应设置随机超时。", "e4", None, 16),
            ("Raft 私有专题怎么做？", "仅供私有项目。", "private", "p", 16),
            ("Craft 工具用法？", "这与共识无关。", "other", None, 16),
            ("Raft 未来问题？", "测试未来时间。", "future", None, 19),
        ]
        for question, answer, request_id, scope, day in seeds:
            for index, (kind, text) in enumerate((("user_message", question), ("assistant_message", answer))):
                e = event(text, request=request_id, kind=kind, occurred_at=datetime(2026, 12, day, 9, index, tzinfo=UTC))
                writer.submit(e.model_copy(update={"project_id": scope, "conversation_id": "previous-cli-session"}))
        await writer.flush()
    finally:
        await writer.close()

    reader = service()
    await reader.start()
    try:
        from karen.context.contracts import TimeRange
        time_range = TimeRange(start=datetime(2026, 12, 16, tzinfo=UTC),
                               end=datetime(2026, 12, 17, tzinfo=UTC)) if with_date else None
        q = RecallQuery(text="我们讨论过关于 Raft 的哪些方面？", timezone="Asia/Shanghai",
                        current_time_utc=datetime(2026, 12, 18, tzinfo=UTC),
                        conversation_id="new-after-restart", request_id="new",
                        discussion_review=True, time_constraint=time_range)
        result = await reader.recall(q)
        assert result.collection is None
        assert result.coverage["query_kind"] == "detail"
        assert "COLLECTION_INCOMPLETE" not in result.degradations
        assert {e["request_id"] for e in result.discussion_exchanges} == {"e2", "e3", "e4"}
        assert sum("选举超时" in e["question"] for e in result.discussion_exchanges) == 1
        assert any(e["question"].startswith("Rfat") and "匹配" in e["answer"] for e in result.discussion_exchanges)
        assert all(e["user_event_id"] and e["reply_event_id"] for e in result.discussion_exchanges)
        for e in result.discussion_exchanges:
            assert (await reader.load_event(e["user_event_id"])).payload["content"] == e["question"]
        unrelated = await reader.recall(q.model_copy(update={
            "text": "我们以前聊过什么？", "request_id": "no-topic",
        }))
        assert not unrelated.discussion_exchanges
        ordinary = await reader.recall(q.model_copy(update={"discussion_review": False, "time_constraint": None}))
        assert ordinary.collection is None
        assert ordinary.coverage["query_kind"] == "detail"
        assert {item["request_id"] for item in ordinary.discussion_exchanges} >= {"e2", "e3"}
        assert sum("选举超时" in item["question"] for item in ordinary.discussion_exchanges) == 1
    finally:
        await reader.close()
