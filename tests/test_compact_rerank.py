"""Verify rank output compaction without losing historical source grounding."""
import time

import pytest

from dynamic_graph.models.client import ModelResponse
from test_context import event, memory, query  # noqa: F401

from karen.context.contracts import QueryAnalysis, Ranking
from karen.context.retrieval import Retriever
from karen.context.storage import encode


def test_candidate_reasons_can_be_omitted_without_changing_decision_or_history():
    full = {
        "ranking": [
            {"memory_id": f"candidate-{i:02d}", "relevance": ["relevant", "irrelevant", "uncertain"][i % 3],
             "reason": "说明该候选对当前回答的具体贡献，或为何没有增量。"}
            for i in range(40)
        ],
        "history_status": "selected",
        "selected_event_ids": ["source-event"],
        "related_request_ids": ["original-request"],
        "history_reason": "已定位同一问题的原始答复",
    }
    compact = {**full, "ranking": [
        {k: v for k, v in row.items() if k != "reason"} for row in full["ranking"]
    ]}
    def decision(wire):
        return Ranking.model_validate(wire).model_dump(exclude={"ranking": {"__all__": {"reason"}}})

    assert decision(compact) == decision(full)
    assert len(encode(compact).encode()) < len(encode(full).encode()) * 0.6


async def test_history_ranking_accepts_compact_output_without_losing_link_evidence(memory, monkeypatch):
    service, model = memory
    source = event("以前的相关原答复")
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    mid, record = next(iter(stored.items()))

    async def rank(request):
        assert request.input_data["primary_ids"] == [mid]
        assert request.input_data["history_candidates"][0]["event_id"] == source.event_id
        assert "history_reason" in request.task_instruction
        assert "不输出逐条 reason" in request.task_instruction
        return ModelResponse({
            "ranking": [{"memory_id": mid, "relevance": "relevant"}],
            "history_status": "selected",
            "history_reason": "历史答复的来源已定位",
            "related_request_ids": [source.request_id],
            "selected_event_ids": [source.event_id],
        })

    monkeypatch.setattr(model, "generate", rank)
    result = await Retriever(service).rank({
        "primary": [mid], "analysis": QueryAnalysis(search_text="测试", dialogue_dependency="needed"),
        "degraded": [], "anchors": [source], "bundles": {mid: [mid]},
        "memories": {mid: record}, "query": query("测试"), "deadline": time.monotonic() + 15,
    })
    rank = result["ranking"]
    assert result["degraded"] == []
    assert rank.history_status == "selected"
    assert rank.selected_event_ids == [source.event_id]
    assert rank.history_reason == "历史答复的来源已定位"


async def test_rerank_client_swap_preserves_wire_and_decision_guard(memory, monkeypatch):
    """A frozen fixture checks plumbing, not real-model ranking parity."""
    from dataclasses import replace
    from dynamic_graph import FakeModelClient

    service, _ = memory
    source = event("冻结的旧任务答复")
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    mid, record = next(iter(stored.items()))
    primary = [mid]
    state = {
        "primary": primary, "analysis": QueryAnalysis(search_text="查询", dialogue_dependency="needed"),
        "degraded": [], "anchors": [source], "bundles": {mid: primary},
        "memories": {mid: record}, "query": query("查询"), "deadline": time.monotonic() + 20,
    }
    payload = {
        "ranking": [{"memory_id": mid, "relevance": "relevant"}],
        "history_status": "selected",
        "history_reason": "已核对原答复",
        "related_request_ids": [source.request_id],
        "selected_event_ids": [source.event_id],
    }
    thinking = FakeModelClient([payload])
    no_thinking = FakeModelClient([payload])
    monkeypatch.setattr(service, "rerank_model", thinking)
    before = await Retriever(service).rank(state)
    monkeypatch.setattr(service, "rerank_model", no_thinking)
    after = await Retriever(service).rank(state)
    assert before == after
    assert after["ranking"].related_request_ids == [source.request_id]
    assert not after["degraded"]
    assert len(thinking.requests) == len(no_thinking.requests) == 1
    assert replace(thinking.requests[0], timeout_seconds=0) == replace(no_thinking.requests[0], timeout_seconds=0)

    invented = {**payload, "selected_event_ids": ["unknown-event"]}
    invalid = FakeModelClient([invented, invented])
    monkeypatch.setattr(service, "rerank_model", invalid)
    fallback = await Retriever(service).rank(state)
    assert len(invalid.requests) == 2  # Existing bounded history-ID correction.
    assert "RERANK_FAILED_FUSION_ORDER" in fallback["degraded"]
    assert fallback["primary"] == primary and not fallback["ranking"].ranking
    assert fallback["ranking"].history_status == "unavailable"


@pytest.mark.parametrize("case,size", [
    ("partial", 40), ("many_missing", 40), ("unknown", 40), ("duplicate", 40),
    ("wrong_history", 40), ("small_slate", 4), ("omitted_leader", 40), ("omitted_required", 40),
])
async def test_partial_rerank_preserves_only_verified_history(memory, monkeypatch, case, size):
    service, _ = memory
    source = event("已确认的旧任务正文")
    await service.flush(service.submit(event("我住在北京")))
    _, stored, _ = service.storage.snapshot()
    record = next(iter(stored.values()))
    primary = [f"candidate-{i:02d}" for i in range(size)]
    calls = []

    async def rank(request):
        calls.append(request)
        assert request.input_data["primary_ids"] == primary
        ids = primary[:-1]
        if case == "omitted_leader":
            ids = primary[1:]
        elif case == "many_missing":
            ids = ids[:-1]
        elif case == "unknown":
            ids = [*ids, "unknown"]
        elif case == "duplicate":
            ids = [*ids, ids[0]]
        return ModelResponse({
            "ranking": [{"memory_id": key, "relevance": "relevant" if key == ids[-1] else "irrelevant"} for key in reversed(ids)],
            "history_status": "selected",
            "selected_event_ids": [source.event_id],
            "related_request_ids": ["wrong-task" if case == "wrong_history" else source.request_id],
        })

    monkeypatch.setattr(service.rerank_model, "generate", rank)
    state = {
        "primary": primary, "analysis": QueryAnalysis(
            search_text="测试", dialogue_dependency="needed",
            needed_fact_keys=["needed"] if case == "omitted_required" else [],
        ),
        "degraded": [], "anchors": [source], "bundles": {key: [key] for key in primary},
        "memories": {key: record.model_copy(update={
            "memory_id": key, "fact_key": "needed" if key == primary[-1] else "other",
        }) for key in primary},
        "query": query("测试"), "deadline": time.monotonic() + 15,
    }
    retriever = Retriever(service)
    result = await retriever.rank(state)
    assert result["primary"] == primary and len(calls) == 1
    if case == "partial":
        assert result["degraded"] == ["RERANK_PARTIAL_UNVERIFIED"]
        assert result["ranking"].selected_event_ids == [source.event_id]
        assert result["ranking"].related_request_ids == [source.request_id]
        assert [r.memory_id for r in result["ranking"].ranking] == list(reversed(primary[:-1]))
        assembled = (await retriever.assemble({
            **state, **result, "revision": 0, "discussion_search": False, "index_coverage": {},
            "scores": {key: {"fusion_rank": idx} for idx, key in enumerate(primary, 1)},
        }))["result"]
        assert assembled.history.messages[0]["request_id"] == source.request_id
        assert assembled.related_request_ids == [source.request_id]
        assert assembled.m1[-1].evidence_only
        monkeypatch.setattr(service, "budgets", service.budgets.model_copy(update={"context_max_m1": 1}))
        limited = (await retriever.assemble({
            **state, **result, "revision": 0, "discussion_search": False, "index_coverage": {},
            "scores": {key: {"fusion_rank": idx} for idx, key in enumerate(primary, 1)},
        }))["result"]
        assert [hit.memory.memory_id for hit in limited.m1] == [primary[-2]]
        assert limited.related_request_ids == [source.request_id]
        assert [(h.memory.memory_id, h.relevance, h.rerank_rank) for h in assembled.m1] == [
            (primary[-2], "relevant", 1), (primary[-1], "unverified", None),
        ]
    else:
        assert result["degraded"] == ["RERANK_FAILED_FUSION_ORDER"]
        assert result["ranking"].history_status == "unavailable"
        assert not result["ranking"].selected_event_ids
