"""Latency repairs retain validated business output and current recall evidence."""
import asyncio
import copy
import time
import threading

import pytest
from dynamic_graph import (
    DynamicGraphEngine, EngineConfig, ExecutionPolicy, FakeModelClient, GoalSpec, ModelBindings,
)
from dynamic_graph.graph.schemas import SchemaError, validate_value
from karen.model.models import KarenWorkerModel
from karen.model.output_normalization import remove_nonsemantic_output_extras
from karen.context.contracts import QueryAnalysis
from test_final_evidence_handoff import graph_for
from test_context import memory, event, query

SCHEMA = {
    "type": "object", "properties": {
        "evidence": {"type": "array", "items": {"type": "string"}},
        "limitations": {"type": "array", "items": {"type": "string"}},
    }, "required": ["evidence", "limitations"], "additionalProperties": False,
}
VALID = {"evidence": ["A primary source"], "limitations": ["The appendix was unavailable"]}


@pytest.mark.parametrize("extra", [{"note": None}, {"type": "json_object"}, {"unused": None, "type": "json_object"}])
def test_nonsemantic_root_extras_preserve_complete_valid_output(extra):
    raw = {**VALID, **extra}
    saved = copy.deepcopy(raw)
    with pytest.raises(SchemaError):
        validate_value(SCHEMA, raw)
    projected, removed = remove_nonsemantic_output_extras(raw, SCHEMA)
    assert projected == VALID and removed == sorted(extra)
    assert raw == saved
    validate_value(SCHEMA, projected)


@pytest.mark.parametrize("bad", [
    {**VALID, "note": "A new limitation must be preserved"},
    {**VALID, "note": None, "type": "analysis"},
    {"evidence": ["A primary source"], "note": None},
    {"evidence": [42], "limitations": [], "note": None},
    {**VALID, "note": []},
    {**VALID, "note": False},
])
def test_meaningful_or_invalid_payload_is_not_normalized(bad):
    output, removed = remove_nonsemantic_output_extras(bad, SCHEMA)
    assert output is bad and removed == []


def test_open_and_declared_properties_remain_untouched():
    raw = {**VALID, "note": None}
    open_schema = {**SCHEMA, "additionalProperties": True}
    declared = {**SCHEMA, "properties": {**SCHEMA["properties"], "note": {"type": "null"}}}
    for schema in (open_schema, declared):
        result, removed = remove_nonsemantic_output_extras(raw, schema)
        assert result is raw and not removed


@pytest.mark.parametrize("extra", [{"note": None}, {"type": "json_object"}])
async def test_evidence_node_avoids_replanning_or_retry_without_weakening_schema(tmp_path, extra):
    goal = GoalSpec(objective="Read the supplied sources", output_schema=SCHEMA)
    backend = FakeModelClient([{**VALID, **extra}])
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=tmp_path),
        models=ModelBindings(FakeModelClient(), KarenWorkerModel(backend)),
    )
    graph = graph_for(goal)
    before = graph.model_dump_json()
    result = await engine.run_graph(goal=goal, graph_spec=graph, policy=ExecutionPolicy())
    assert result.execution_status == "COMPLETED" and result.output_complete
    assert result.outputs == VALID
    assert len(backend.requests) == 1
    assert graph.model_dump_json() == before


def retrieval_state(text):
    return {
        "query": query(text), "analysis": QueryAnalysis(search_text=text),
        "degraded": [], "discussion_search": False, "deadline": time.monotonic() + 10,
    }


@pytest.mark.asyncio
async def test_independent_vector_and_database_preparation_overlap_with_same_candidates(memory, monkeypatch):
    service, _ = memory
    await service.flush(service.submit(event("我住在北京。")))
    async with service.foreground():
        before = await service._retriever.retrieve(retrieval_state("北京"))
        original_snapshot = service.storage.retrieval_snapshot
        original_embed = service.embed
        embed_started = threading.Event()
        read_started = threading.Event()
        elapsed = {}
        def snapshot(*args):
            read_started.set()
            assert embed_started.wait(1), "snapshot was not overlapped"
            t = time.monotonic()
            time.sleep(.13)
            result = original_snapshot(*args)
            elapsed["db"] = time.monotonic() - t
            return result
        async def embed(*args, **kwargs):
            embed_started.set()
            assert await asyncio.to_thread(read_started.wait, 1), "embedding was not overlapped"
            t = time.monotonic()
            await asyncio.sleep(.18)
            result = await original_embed(*args, **kwargs)
            elapsed["embed"] = time.monotonic() - t
            return result
        monkeypatch.setattr(service.storage, "retrieval_snapshot", snapshot)
        monkeypatch.setattr(service, "embed", embed)
        t = time.monotonic()
        after = await service._retriever.retrieve(retrieval_state("北京"))
        wall = time.monotonic() - t
        assert after["primary"] == before["primary"]
        assert after["memories"] == before["memories"]
        assert after["scores"] == before["scores"]
        assert wall < elapsed["db"] + elapsed["embed"] - .04
        print("overlap", round(elapsed["db"]+elapsed["embed"],3), round(wall,3), flush=True)


@pytest.mark.asyncio
async def test_parallel_read_refreshes_if_database_changes_during_embedding(memory, monkeypatch):
    service, _ = memory
    await service.flush(service.submit(event("我住在北京。")))
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    original_snapshot = service.storage.retrieval_snapshot
    original_versioned = service.storage.retrieval_snapshot_with_generation
    original_embed = service.embed
    count = []
    def snapshot(*args):
        count.append(1)
        return original_snapshot(*args)
    def versioned(*args):
        result = original_versioned(*args)
        loop.call_soon_threadsafe(ready.set)
        return result
    async def embed(*args, **kwargs):
        await ready.wait()
        # Changes coverage while query embedding is in progress.
        service.submit(event("另一轮新消息", request="fresh"), deferred=True)
        await service._queue.join()
        return await original_embed(*args, **kwargs)
    monkeypatch.setattr(service.storage, "retrieval_snapshot", snapshot)
    monkeypatch.setattr(service.storage, "retrieval_snapshot_with_generation", versioned)
    monkeypatch.setattr(service, "embed", embed)
    async with service.foreground():
        result = await service._retriever.retrieve(retrieval_state("北京"))
    assert len(count) == 2
    assert result["index_coverage"]["derived_held"] >= 1


def test_read_only_connections_do_not_advance_fence_but_any_write_does(tmp_path):
    from karen.context.storage import Storage
    storage = Storage(tmp_path)
    storage.initialize()
    _, generation = storage.retrieval_snapshot_with_generation("query")
    storage.retrieval_snapshot("query")
    assert storage.retrieval_generation_matches(generation)
    with storage.connection() as conn:
        conn.execute("UPDATE meta SET value=value+1 WHERE key='revision'")
    assert not storage.retrieval_generation_matches(generation)


def test_custom_classification_output_does_not_discard_type_discriminator():
    schema = {
        "type": "object", "properties": {"category": {"type": "string"}},
        "required": ["category"], "additionalProperties": False,
    }
    raw = {"category": "technical data", "type": "json_object"}
    output, fields = remove_nonsemantic_output_extras(raw, schema)
    assert output is raw and not fields
