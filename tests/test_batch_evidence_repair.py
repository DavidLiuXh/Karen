"""Scope evidence repair to failed rows without replacing independently valid ones."""
from dynamic_graph.models.client import ModelResponse
import pytest

from karen.context import ContextMemory
from karen.context.storage import encode
from test_context import LocalEmbeddings, MemoryModel, event


@pytest.mark.parametrize("after_valid", [False, True])
@pytest.mark.parametrize("damage", ["evidence", "status", "actions_type", "summary_type", "fact_type"])
async def test_single_bad_batch_entry_repairs_only_that_entry(tmp_path, after_valid, damage):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    whole, repairs, first_clean = [], [], {}
    base_generate = model.generate
    try:
        anchor = service.submit(event("先前背景。"), raw_only=True)
        texts = ["需要核验的新记录。"] + [f"完整且已核验的结果 {i}。" * 60 for i in range(4)]
        if after_valid:
            texts.append(texts.pop(0))
        receipts = [service.submit(event(text), deferred=True) for text in texts]
        bad = receipts[-1 if after_valid else 0].event_id
        all_ids = [r.event_id for r in receipts]

        async def generate(request):
            response = await base_generate(request)
            data = request.input_data
            if request.role != "memory_extract" or "new_event_ids" not in data:
                return response
            if "validation_error" not in data:
                whole.append(data)
                for row in response.payload["events"]:
                    if row["event_id"] == bad:
                        if damage == "status":
                            row["summaries"][0]["actions"] = [{"status": "unconfirmed"}]
                        elif damage == "actions_type":
                            row["summaries"][0]["actions"] = "not a list"
                        elif damage == "summary_type":
                            row["summaries"][0] = "not an object"
                        elif damage == "fact_type":
                            row["facts"] = "not a list"
                        else:
                            row["summaries"][0]["evidence"][0]["pointer"] = "/payload/not_present"
                    else:
                        # A later opportunistic rewrite would not be equivalent.
                        original = row["summaries"][0]["text"]
                        row["summaries"][0]["text"] = f"已核验：{original}"
                        first_clean[row["event_id"]] = row["summaries"][0]["text"]
            else:
                repairs.append(data)
                invalid = next(row for row in response.payload["events"] if row["event_id"] == bad)
                # Legitimate background evidence must still be available to the bad row.
                invalid["summaries"][0]["evidence"].append({
                    "event_id": anchor.event_id, "pointer": "/payload/content", "quote": "先前背景。",
                })
            return response

        model.generate = generate
        service.finish_request("conversation", "task-1")
        await service.flush()

        assert len(whole) == len(repairs) == 1
        repair, = repairs
        print(f"repair fixture after_valid={after_valid}: "
              f"input_bytes={len(encode(repair).encode())}, entries={len(repair['new_event_ids'])}")
        assert set(whole[0]["new_event_ids"]) == set(all_ids)
        assert repair["new_event_ids"] == [bad]
        assert [row["event_id"] for row in repair["previous_response"]["events"]] == [bad]
        i = all_ids.index(bad)
        assert {row["event_id"] for row in repair["events"]} == {anchor.event_id, *all_ids[:i + 1]}
        if not after_valid:
            assert len(encode(repair).encode()) < len(encode(whole[0]).encode()) // 2
        _, memories, _ = service.storage.snapshot()
        for ref, expected in first_clean.items():
            assert any(m.text == expected and any(s.event_id == ref for s in m.sources) for m in memories.values())
        repaired = next(m for m in memories.values() if any(s.event_id == bad for s in m.sources))
        assert {s.event_id for s in repaired.sources} == {bad, anchor.event_id}
        assert all(s.pointer == "/payload/content" for m in memories.values() for s in m.sources)
    finally:
        await service.close()


@pytest.mark.parametrize("inject_extra", [False, True])
async def test_scoped_repair_cannot_replace_good_event_or_cite_future(tmp_path, inject_extra):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    calls = []
    base_generate = model.generate
    try:
        first, second = [
            service.submit(event(text), deferred=True) for text in ("前一条。", "后一条。")
        ]

        async def generate(request):
            response = await base_generate(request)
            data = request.input_data
            if request.role == "memory_extract" and "new_event_ids" in data:
                calls.append(data)
                first_row = next(row for row in response.payload["events"] if row["event_id"] == first.event_id)
                first_row["summaries"][0]["evidence"].append({
                    "event_id": second.event_id, "pointer": "/payload/content", "quote": "后一条。",
                })
                if inject_extra and len(calls) == 2 and second.event_id not in data["new_event_ids"]:
                    # A valid-looking extra repair row is still a contract violation.
                    response = ModelResponse({"events": [*response.payload["events"], {
                        "event_id": second.event_id, "facts": [], "summaries": [],
                    }]})
            return response

        model.generate = generate
        service.finish_request("conversation", "task-1")
        await service.flush()
        assert len(calls) == 2
        assert calls[1]["new_event_ids"] == [first.event_id]
        singles = [r.input_data.get("new_event_id") for r in model.requests
                   if r.role == "memory_extract" and "new_event_id" in r.input_data]
        assert singles == [first.event_id]
        _, memories, _ = service.storage.snapshot()
        assert any(m.text == "前一条。" and {s.event_id for s in m.sources} == {first.event_id} for m in memories.values())
        assert any(m.text == "后一条。" and {s.event_id for s in m.sources} == {second.event_id} for m in memories.values())
    finally:
        await service.close()


async def test_failed_todo_row_preserves_whole_batch_repair(tmp_path):
    from test_proactive_todos import COMMITMENT, RESCHEDULE, TodoModel, change
    from test_proactive_todos import event as todo_event
    from karen.context.todos import TodoStore

    model = TodoModel({
        COMMITMENT: [change("add", COMMITMENT, "提交报表")],
        RESCHEDULE: [change("reschedule", RESCHEDULE, "提交报表")],
    })
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    calls = []
    base_generate = model.generate
    try:
        first = todo_event("first", COMMITMENT)
        second = todo_event("second", RESCHEDULE, offset=1).model_copy(update={"request_id": first.request_id})
        for item in (first, second):
            service.submit(item, deferred=True)

        async def generate(request):
            response = await base_generate(request)
            data = request.input_data
            if request.role == "memory_extract" and "new_event_ids" in data:
                calls.append(data)
                if len(calls) == 1:
                    response.payload["events"][0]["summaries"][0]["evidence"][0]["pointer"] = "/payload/not_present"
            return response

        model.generate = generate
        service.finish_request(first.conversation_id, first.request_id)
        await service.flush()
        assert len(calls) == 2
        assert calls[1]["new_event_ids"] == [first.event_id, second.event_id]
        assert set(calls[1]["todo_local_dates"]) == {first.event_id, second.event_id}
        assert [row["title"] for row in TodoStore(service.storage).open()] == ["提交报表"]
    finally:
        await service.close()


@pytest.mark.parametrize("damage", ["top_level", "row_field", "wrong_id", "duplicate_id"])
async def test_schema_scope_requires_exact_envelope_ids_and_safe_fields(tmp_path, damage):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    calls = []
    base_generate = model.generate
    try:
        receipts = [service.submit(event(text), deferred=True) for text in ("前一条。", "后一条。")]
        ids = [receipt.event_id for receipt in receipts]

        async def generate(request):
            response = await base_generate(request)
            if request.role == "memory_extract" and "new_event_ids" in request.input_data:
                calls.append(request.input_data)
                if len(calls) == 1:
                    first, second = response.payload["events"]
                    first["summaries"][0]["actions"] = "not a list"
                    if damage == "top_level":
                        response.payload["unrecognized"] = True
                    elif damage == "row_field":
                        first["unrecognized"] = True
                    elif damage == "wrong_id":
                        second["event_id"] = "not-in-the-batch"
                    else:
                        second["event_id"] = first["event_id"]
            return response

        model.generate = generate
        service.finish_request("conversation", "task-1")
        await service.flush()
        assert len(calls) == 2
        assert calls[1]["new_event_ids"] == ids
        assert len(calls[1]["previous_response"]["events"]) == 2
    finally:
        await service.close()


async def test_exhausted_batch_reuses_workflow_date_and_good_user_summary(tmp_path):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    original = model.generate
    user = event("请查当天结果。")
    goal = event("", kind="goal_created").model_copy(update={
        "payload": {"inputs": {"workflow_parameters": {"date": "2026-12-26"}}},
    })
    result = event("", kind="task_result").model_copy(update={
        "payload": {"execution_status": "COMPLETED", "outputs": {"limitations": ["示例"]}},
    })
    try:
        async def generate(request):
            response = await original(request)
            if request.role != "memory_extract":
                return response
            for row in response.payload.get("events", []):
                item = row["event_id"]
                if item in {goal.event_id, result.event_id}:
                    row["summaries"] = [{
                        "text": "日期" if item == goal.event_id else "结果",
                        "event_kind": "statement",
                        "evidence": [{"event_id": item, "pointer": (
                            "/payload/inputs/workflow_parameters/date" if item == goal.event_id
                            else "/payload/limitations"
                        ), "quote": None}],
                    }]
            if request.input_data.get("new_event_id") == result.event_id:
                response.payload["summaries"] = [{
                    "text": "结果", "event_kind": "statement", "evidence": [{
                        "event_id": result.event_id, "pointer": "/payload/outputs/limitations/0", "quote": "示例",
                    }],
                }]
            return ModelResponse(
                response.payload, response_metadata={"model": (
                    "initial-batch-model" if request.input_data.get("new_event_ids") == [user.event_id, goal.event_id, result.event_id]
                    else "later-model"
                )},
            )

        model.generate = generate
        for raw in user, goal, result:
            service.submit(raw, deferred=True)
        service.finish_request("conversation", "task-1")
        await service.flush()
        requests = [r.input_data for r in model.requests if r.role == "memory_extract"]
        assert len(requests) == 3
        assert requests[1]["new_event_ids"] == [result.event_id]
        assert requests[2]["new_event_id"] == result.event_id
        _, memories, _ = service.storage.snapshot()
        sources = {(s.event_id, s.pointer, s.quote) for m in memories.values() for s in m.sources}
        assert (goal.event_id, "/payload/inputs/workflow_parameters/date", "2026-12-26") in sources
        assert (result.event_id, "/payload/outputs/limitations/0", "示例") in sources
        assert (user.event_id, "/payload/content", "请查当天结果。") in sources
        assert {m.extractor_model for m in memories.values() if any(
            source.event_id == goal.event_id for source in m.sources
        )} == {"initial-batch-model"}
    finally:
        await service.close()


async def test_partial_retry_schema_failure_preserves_other_repaired_row(tmp_path):
    model = MemoryModel()
    service = ContextMemory(root_dir=tmp_path, model=model, embeddings=LocalEmbeddings())
    await service.start()
    base_generate = model.generate
    try:
        first, second, third = [
            service.submit(event(text), deferred=True)
            for text in ("原始有效。", "重试后有效。", "仍需单独抽取。")
        ]

        async def generate(request):
            response = await base_generate(request)
            data = request.input_data
            if request.role != "memory_extract" or "new_event_ids" not in data:
                return response
            for row in response.payload["events"]:
                if "validation_error" not in data:
                    if row["event_id"] in {second.event_id, third.event_id}:
                        row["facts"] = "invalid schema"
                elif row["event_id"] == third.event_id:
                    row["facts"] = "still invalid"
            return ModelResponse(response.payload, response_metadata={"model": (
                "repair-model" if "validation_error" in data else "first-model"
            )})

        model.generate = generate
        service.finish_request("conversation", "task-1")
        await service.flush()
        inputs = [request.input_data for request in model.requests if request.role == "memory_extract"]
        assert len(inputs) == 3
        assert inputs[1]["new_event_ids"] == [second.event_id, third.event_id]
        assert inputs[2]["new_event_id"] == third.event_id
        _, memories, _ = service.storage.snapshot()
        assert all(any(any(s.event_id == receipt.event_id for s in m.sources)
                       for m in memories.values()) for receipt in (first, second, third))
        assert {m.extractor_model for m in memories.values() if any(
            source.event_id == second.event_id for source in m.sources
        )} == {"repair-model"}
    finally:
        await service.close()
