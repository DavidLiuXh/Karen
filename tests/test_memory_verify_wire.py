"""Keep all decision inputs while letting unchanged evidence share a prefix."""
import json

import pytest

from karen.context.contracts import Extraction
from test_context import event, memory


def wire(input_data):
    # LangChain model adapter sends this dict as JSON, without sorting keys.
    return json.dumps({"task_instruction": "stable verifier prompt", "input_data": input_data},
                      ensure_ascii=False, allow_nan=False).encode()


def prefix_len(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))


async def test_verifier_default_keeps_original_wire_and_existing_rows(memory, monkeypatch):
    from dynamic_graph.models.client import ModelResponse

    service, model = memory
    base = model.generate
    seen = []

    async def generate(request):
        if request.role == "memory_verify" and request.input_data["existing"]:
            seen.append(request.input_data)
            return ModelResponse({"decisions": [
                {"candidate_id": f["candidate_id"], "verification": "rejected",
                 "operation": "ignore", "reason": "fixture only: keep existing records stable"}
                for f in request.input_data["candidates"]
            ]})
        return await base(request)

    monkeypatch.setattr(model, "generate", generate)
    await service.flush(service.submit(event("我住在北京", request="first")))
    _, memories, _ = service.storage.snapshot()
    prior, = [m for m in memories.values() if m.layer == "m1"]
    for text in ("我以前住在北京", "从前很长一段时间住在北京"):
        await service.flush(service.submit(event(text, request=text)))

    left, right = seen
    old_left, old_right = (
        {k: data[k] for k in ("candidates", "events", "existing")} for data in seen
    )
    assert left == old_left and right == old_right
    assert left["existing"] == right["existing"] == [prior.context()]
    assert len(wire(left)) == len(wire(old_left))
    before = prefix_len(wire(old_left), wire(old_right))
    after = prefix_len(wire(left), wire(right))
    print(f"repeated verifier prefix fixture: {before} -> {after} wire bytes")
    assert after == before
    assert list(left) == ["candidates", "events", "existing"]


@pytest.mark.parametrize("source_mode", ["same", "different_event", "changed_period", "other_active"])
async def test_verify_replay_shortcut_requires_same_immutable_evidence(memory, source_mode):
    from karen.context.contracts import TemporalValue

    service, model = memory
    first = service.submit(event("我住在北京", request="original"))
    await service.flush(first)
    original = service.storage.load_event(first.event_id)
    job = service.storage.job(first.event_id)
    extraction = Extraction.model_validate_json(job["extraction"])
    actual = original
    if source_mode == "different_event":
        later = service.submit(event("我住在北京", request="a-new-turn"), raw_only=True)
        await service.flush(later)
        actual = service.storage.load_event(later.event_id)
        extraction = extraction.model_copy(update={"facts": [
            fact.model_copy(update={"evidence": [
                ev.model_copy(update={"event_id": actual.event_id}) for ev in fact.evidence
            ]}) for fact in extraction.facts
        ], "summaries": []})
    elif source_mode == "changed_period":
        extraction = extraction.model_copy(update={"facts": [
            fact.model_copy(update={"valid_from": TemporalValue(
                value="2020-01-01", precision="day", timezone="Asia/Shanghai",
            )}) for fact in extraction.facts
        ]})
    elif source_mode == "other_active":
        from dynamic_graph.models.client import ModelResponse

        base = model.generate
        model.fact_key = "different.slot"

        async def add_other_fact(request):
            response = await base(request)
            if request.role == "memory_verify":
                return ModelResponse({"decisions": [
                    {"candidate_id": fact["candidate_id"], "verification": "supported",
                     "operation": "new", "reason": "fixture: independent semantic slot"}
                    for fact in request.input_data["candidates"]
                ]})
            return response

        model.generate = add_other_fact
        try:
            await service.flush(service.submit(event("我还去过北京", request="another-fact")))
        finally:
            model.generate = base
        _, records, _ = service.storage.snapshot()
        assert len([old for old in records.values() if old.layer == "m1" and old.state == "active"]) == 2

    before = len([req for req in model.requests if req.role == "memory_verify"])
    state = {"event_id": actual.event_id, "allowed_events": {actual.event_id: actual},
             "extraction": extraction, "model_info": {}}
    result = await service._extractor.verify(state)
    after = len([req for req in model.requests if req.role == "memory_verify"])
    assert after - before == (0 if source_mode == "same" else 1)
    if source_mode == "same":
        old, = result["existing"].values()
        decision, = result["verification"].decisions
        assert decision.operation == "reinforce" and decision.matched_ids == [old.memory_id]
        changes = service._extractor.build_changes({**state, **result})
        assert [m for m in changes if m.layer == "m1"] == [old]


def expand_rows(blob):
    header = blob["existing_encoding"]
    assert header["version"] == "compact_v1"
    return [
        {**header["records"], **row, "sources": [
            {**header["sources"], **source} for source in row["sources"]
        ]}
        for row in blob["existing"]
    ]


@pytest.mark.parametrize("force_fallback", [False, True])
@pytest.mark.parametrize("wire_mode", ["compact_v1", "prefix_v2", "prefix_default"])
async def test_compact_opt_in_wires_every_selected_fact_and_source_losslessly(memory, monkeypatch, force_fallback, wire_mode):
    from dynamic_graph.models.client import ModelResponse
    from karen.context import ContextMemory
    from karen.context.prompts import VERIFY, VERIFY_COMPACT_EXISTING_V1, VERIFY_PREFIX_EXISTING_V2
    from karen.context.verification_wire import verifier_wire_bytes, restore_prefix_existing
    from test_context import LocalEmbeddings

    old_service, model = memory
    await old_service.flush(old_service.submit(event("我住在北京", request="first")))
    _, memories, _ = old_service.storage.snapshot()
    prior, = [m for m in memories.values() if m.layer == "m1"]
    storage_root = old_service.root_dir
    await old_service.close()
    if wire_mode=="prefix_default":
        monkeypatch.delenv("KAREN_MEMORY_VERIFY_WIRE",raising=False)
        monkeypatch.setattr(model,"metadata",{"memory_query_history_prefix_supported":True},raising=False)
    else:
        monkeypatch.setenv("KAREN_MEMORY_VERIFY_WIRE", wire_mode)
    service = ContextMemory(root_dir=storage_root, model=model, embeddings=LocalEmbeddings())
    await service.start()
    original_snapshot = service.storage.snapshot
    original_keyword = service.storage.keyword_ranks
    base = model.generate
    new_rows = {}
    seen = []
    for i in range(35):
        mid = f"fixture-{i:03d}"
        source = prior.sources[0].model_copy(update={"event_id": f"evidence-{i:03d}", "quote": f"记录 {i}."})
        new_rows[mid] = prior.model_copy(update={
            "memory_id": mid, "fact_key": f"fixture.key{i}", "value": i,
            "sources": [source], "state": "conflicted" if i == 2 else "active",
            "conflict_group_id": "conflict-fixture" if i == 2 else None,
            "corrects": ["predecessor-fixture"] if i == 3 else [],
        })

    def snapshot(*args, **kwargs):
        revision, records, vectors = original_snapshot(*args, **kwargs)
        return revision, {**records, **new_rows}, vectors

    def keyword_ranks(*args, **kwargs):
        found = original_keyword(*args, **kwargs)
        return {**found, "m1": list(new_rows)}

    async def generate(request):
        if request.role == "memory_verify":
            seen.append(request)
            if force_fallback and len(seen) == 1:
                return ModelResponse({"invalid": []})
            return ModelResponse({"decisions": [
                {"candidate_id": f["candidate_id"], "verification": "rejected",
                 "operation": "ignore", "reason": "fixture only: no writes to synthetic evidence"}
                for f in request.input_data["candidates"]
            ]})
        return await base(request)

    monkeypatch.setattr(service.storage, "snapshot", snapshot)
    monkeypatch.setattr(service.storage, "keyword_ranks", keyword_ranks)
    monkeypatch.setattr(model, "generate", generate)
    try:
        await service.flush(service.submit(event("我以前住在北京", request="compact")))
        assert len(seen) == (2 if force_fallback else 1)
        sent = seen[0]
        expanded = expand_rows(sent.input_data) if wire_mode=="compact_v1" else restore_prefix_existing(sent.input_data)
        expected = [prior.context(), *(r.context() for r in list(new_rows.values())[:30])]
        assert expanded == expected
        if force_fallback:
            repair = seen[1]
            assert repair.input_data["existing"] == expected
            assert "existing_encoding" not in repair.input_data
            assert repair.input_data["candidates"] == sent.input_data["candidates"]
            assert repair.input_data["events"] == sent.input_data["events"]
            assert repair.timeout_seconds <= sent.timeout_seconds
        original = {"candidates": sent.input_data["candidates"], "events": sent.input_data["events"], "existing": expected}
        before = verifier_wire_bytes(VERIFY, original)
        after = verifier_wire_bytes(VERIFY + (VERIFY_COMPACT_EXISTING_V1 if wire_mode=="compact_v1" else VERIFY_PREFIX_EXISTING_V2), sent.input_data)
        print(f"opt-in compact verification fixture: {before} -> {after} wire bytes, {len(expanded)} rows")
        assert after < 0.9 * before
    finally:
        await service.close()


def test_compact_projection_retains_missing_vs_false_and_nondefault_versions():
    from karen.context.verification_wire import compact_existing

    originals = [
        {"memory_id": "a", "layer": "m1", "valid_from": None, "state": "active",
         "sources": [{"event_id": "a-source", "quote": None, "storage_state": "failed"}]},
        {"memory_id": "b", "layer": "m1", "valid_from": "scope-bound", "state": "conflicted",
         "sources": [{"event_id": "b-source", "quote": "b", "quote_truncated": False,
                      "storage_state": "persisted"}]},
    ]
    assert expand_rows(compact_existing(originals)) == originals
