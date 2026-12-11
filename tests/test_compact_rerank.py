"""Verify rank output compaction without losing historical source grounding."""
import time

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
