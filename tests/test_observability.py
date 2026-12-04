"""Observable behavior and failure boundaries; no real API or user directories."""

import asyncio
import json
import socket
import socketserver
import threading
import time
import urllib.error
import urllib.request
from uuid import uuid4

import pytest
from dynamic_graph import FakeModelClient, ModelRequest
from dynamic_graph.models.client import ModelCallError, ModelResponse

from karen.observability import ObservedModel, Observer
from karen.observability.checks import check_trace
from karen.observability.viewer import TraceStore, background_server, create_server


def request():
    return ModelRequest(
        role="intent",
        system_instruction="instruction",
        task_instruction="task",
        input_data={"text": "请写邮件"},
        output_schema={"type": "object"},
    )


def read_events(root):
    return [
        json.loads(line)
        for path in (root / "traces").glob("*.jsonl")
        for line in path.read_text().splitlines()
    ]


async def test_weixin_channel_events_are_visible_without_an_agent_task_and_redacted(tmp_path):
    observer = Observer(tmp_path)
    await observer.start()
    with observer.span("weixin.delivery"):
        observer.emit("weixin.delivery_failed", status="error", data={
            "error_code": "WEIXIN_NETWORK_FAILED", "context_token": "secret",
        })
    await observer.close()
    listing = TraceStore(tmp_path).tasks()
    assert listing["tasks"] == []
    event = listing["channel_events"][0]
    assert event["event_type"] == "weixin.delivery_failed"
    assert event["data"]["context_token"] == "[REDACTED]"
    assert TraceStore(tmp_path).trace(event["trace_id"])["events"]


async def test_concurrent_turns_keep_causal_identity_and_actual_usage(tmp_path):
    observer = Observer(tmp_path)
    await observer.start()

    class Backend:
        metadata = {"model": "synthetic"}

        async def generate(self, value):
            await asyncio.sleep(0)
            return ModelResponse(
                {"answer": "ok"},
                usage={"input_tokens": 12, "output_tokens": 4},
                provider_request_id="provider-1",
            )

    model = ObservedModel(Backend(), observer)
    identities = {}

    async def turn(name):
        trace_id = uuid4().hex
        identities[name] = trace_id
        with observer.span("turn", trace_id=trace_id, request_id=name):
            response = await model.generate(request())
            assert response.payload == {"answer": "ok"}
        assert observer.context() == {}

    await asyncio.gather(turn("task-A"), turn("task-B"))
    await observer.close()
    events = read_events(tmp_path)
    for name, trace_id in identities.items():
        own = [e for e in events if e.get("request_id") == name]
        assert {e["trace_id"] for e in own} == {trace_id}
        root = next(e for e in own if e["stage"] == "turn" and e["event_type"] == "span.started")
        model_start = next(
            e for e in own if e["stage"] == "model.call" and e["event_type"] == "span.started"
        )
        assert model_start["parent_span_id"] == root["span_id"]
        end = next(
            e for e in own if e["stage"] == "model.call" and e["event_type"] == "span.finished"
        )
        assert end["data"]["usage"] == {"input_tokens": 12, "output_tokens": 4}
        assert end["duration_ms"] >= 0


async def test_redaction_precedes_clipping_and_does_not_change_model_data(tmp_path):
    secret = "a-known-credential"
    observer = Observer(tmp_path, sensitive_values=(secret,))
    backend = FakeModelClient([ModelResponse({"text": secret})])
    original = request()
    original.input_data["password"] = "short-secret"
    original.input_data["text"] = secret + " api_key=embedded-secret " + "长" * 9000
    await observer.start()
    with observer.span("turn"):
        response = await ObservedModel(backend, observer).generate(original)
    await observer.close()
    raw = "".join(p.read_text() for p in (tmp_path / "traces").glob("*.jsonl"))
    assert secret not in raw and "short-secret" not in raw and "embedded-secret" not in raw
    assert backend.requests[0] is original and response.payload["text"] == secret
    events = read_events(tmp_path)
    record = next(e for e in events if e["event_type"] == "model.request")
    assert record["data"]["input"]["text"]["truncated"]
    assert record["data"]["input"]["password"] == "[REDACTED]"
    assert all(p.stat().st_mode & 0o077 == 0 for p in (tmp_path / "traces").iterdir())


async def test_model_failure_and_cancellation_preserve_original_exception(tmp_path):
    observer = Observer(tmp_path)
    await observer.start()
    failure = ModelCallError("AUTH_FAILED", "do not log this secret", retryable=False)
    with observer.span("turn"):
        with pytest.raises(ModelCallError) as raised:
            await ObservedModel(FakeModelClient([failure]), observer).generate(request())
        assert raised.value is failure

        class Blocked:
            async def generate(self, value):
                await asyncio.Event().wait()

        call = asyncio.create_task(ObservedModel(Blocked(), observer).generate(request()))
        await asyncio.sleep(0)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    await observer.close()
    events = read_events(tmp_path)
    assert any(e["status"] == "cancelled" for e in events)
    assert any(
        e["event_type"] == "model.error" and e["data"]["error_code"] == "AUTH_FAILED"
        for e in events
    )
    assert "do not log this secret" not in json.dumps(events)


async def test_model_error_records_safe_provider_cause_codes(tmp_path):
    observer = Observer(tmp_path)
    await observer.start()
    failure = ModelCallError(
        "MODEL_UNAVAILABLE", "credential secret", retryable=True, details={"http_status": 503}
    )
    cause = OSError(61, "provider body secret")
    failure.__cause__ = cause
    with observer.span("turn"):
        with pytest.raises(ModelCallError) as raised:
            await ObservedModel(FakeModelClient([failure]), observer).generate(request())
        assert raised.value is failure
    await observer.close()
    events = read_events(tmp_path)
    diagnostic = next(e["data"] for e in events if e["event_type"] == "model.error")
    assert diagnostic["http_status"] == 503 and diagnostic["errno"] == 61
    assert diagnostic["cause_types"] == ["ConnectionRefusedError"]
    assert "credential secret" not in json.dumps(
        events
    ) and "provider body secret" not in json.dumps(events)


async def test_queue_overflow_does_not_wait_and_is_reported(tmp_path, caplog):
    observer = Observer(tmp_path)
    await observer.start()
    with observer.span("turn"):
        for i in range(600):
            observer.emit("sample", data={"i": i})
    assert observer.dropped > 0
    await asyncio.wait_for(observer.close(), 5)
    health = json.loads(next((tmp_path / "traces").glob("*.health.json")).read_text())
    assert health["dropped"] > 0
    assert "observation gap" in caplog.text


async def test_disk_error_and_summary_error_do_not_fail_business_function(tmp_path, monkeypatch):
    observer = Observer(tmp_path)
    await observer.start()

    def fail(*args):
        raise OSError("disk offline")

    monkeypatch.setattr(observer, "_append", fail)

    async def business(state):
        return {"answer": "completed"}

    def invalid_summary(result):
        raise ValueError("invalid summary")

    assert await observer.node("business", business, invalid_summary)({}) == {"answer": "completed"}
    await observer.close()
    assert observer.write_failures > 0
    assert TraceStore(tmp_path).tasks()["coverage"]["gaps"]


async def test_storage_initialization_failure_leaves_observer_disabled(tmp_path):
    root = tmp_path / "not-a-directory"
    root.write_text("existing file")
    observer = Observer(root)
    await observer.start()
    assert await ObservedModel(FakeModelClient([{"answer": "ok"}]), observer).generate(
        request()
    ) == ModelResponse({"answer": "ok"})
    await observer.close()
    assert observer.write_failures == 1


def test_partial_tail_and_corrupt_line_do_not_invent_finished_state(tmp_path):
    path = tmp_path / "traces"
    path.mkdir()
    trace_id = uuid4().hex
    start = {
        "trace_id": trace_id,
        "span_id": "span",
        "stage": "turn",
        "event_type": "span.started",
        "request_id": "task",
        "timestamp_utc": "2026-10-03T01:00:00+00:00",
    }
    (path / f"{trace_id}.jsonl").write_text(json.dumps(start) + '\n{bad}\n{"event_type":')
    store = TraceStore(tmp_path)
    tasks = store.tasks()["tasks"]
    assert tasks[0]["status"] == "nonterminal"
    detail = store.trace(trace_id)
    assert detail["coverage"]["invalid_lines"] == 1
    assert detail["coverage"]["unfinished_tail"]
    assert all(check["status"] == "unknown" for check in detail["checks"])


def test_input_list_waits_for_input_record_but_preserves_failed_input(tmp_path):
    directory = tmp_path / "traces"
    directory.mkdir()
    trace_id = uuid4().hex
    path = directory / f"{trace_id}.jsonl"
    start = {"trace_id": trace_id, "stage": "input", "event_type": "span.started",
             "timestamp_utc": "2026-10-07T00:00:00Z", "data": {}}
    path.write_text(json.dumps(start) + "\n")
    store = TraceStore(tmp_path)
    assert store.tasks()["tasks"] == []
    received = {**start, "event_type": "input.received", "data": {"text": "完整用户输入"}}
    with path.open("a") as handle:
        handle.write(json.dumps(received) + "\n")
    assert store.tasks()["tasks"][0]["input"] == "完整用户输入"
    finished = {**start, "event_type": "span.finished", "status": "failed"}
    path.write_text(json.dumps(start) + "\n" + json.dumps(finished) + "\n")
    assert store.tasks()["tasks"][0]["status"] == "failed"


def test_viewer_refuses_arbitrary_paths_and_symlink_records(tmp_path):
    store = TraceStore(tmp_path)
    with pytest.raises(ValueError):
        store.trace("../../secret")
    traces = tmp_path / "traces"
    traces.mkdir()
    outside = tmp_path / "sensitive.json"
    outside.write_text('{"secret": "never show"}')
    trace_id = uuid4().hex
    (traces / f"{trace_id}.jsonl").symlink_to(outside)
    assert store.tasks()["tasks"] == []
    assert store.trace(trace_id)["coverage"]["unavailable"]


async def test_long_trace_list_reads_terminal_tail(tmp_path):
    observer = Observer(tmp_path)
    await observer.start()
    trace_id = uuid4().hex
    with observer.span("turn", trace_id=trace_id, request_id="long") as end:
        for i in range(40):
            observer.emit("sample", data={"text": "x" * 7000})
            await asyncio.sleep(0)
        end["outcome"] = "COMPLETED"
    await observer.close()
    task = TraceStore(tmp_path).tasks()["tasks"][0]
    assert task["outcome"] == "COMPLETED"
    assert task["coverage"]["partial"]


def test_recorded_behavior_checks_do_not_claim_business_acceptance():
    events = [
        {
            "stage": "turn",
            "trace_id": "a",
            "event_type": "span.finished",
            "data": {"outcome": "needs_clarification"},
        },
        {
            "event_type": "execution.started",
            "trace_id": "b",
            "data": {
                "goal": {"context": {"memory": {"history": {"status": "none", "messages": []}}}}
            },
        },
        {
            "event_type": "memory.recalled",
            "data": {
                "degradations": ["RERANK_FAILED_FUSION_ORDER"],
                "m1": [{"relevance": "unverified", "rerank_rank": None}],
                "m2": [],
            },
        },
    ]
    events.append({"event_type": "intent.routed", "trace_id": "c", "data": {"route": "respond"}})
    assert [c["status"] for c in check_trace(events, {})] == ["pass"] * 4
    events[1]["trace_id"] = "a"
    events[1]["data"]["goal"]["context"]["memory"]["history"]["messages"] = [
        {"content": "unrelated"}
    ]
    events[2]["data"]["m1"][0]["relevance"] = "relevant"
    assert [c["status"] for c in check_trace(events, {})] == ["fail", "fail", "fail", "pass"]
    assert [c["status"] for c in check_trace([], {"partial": True})] == ["unknown"] * 4

    events.append({"event_type": "execution.started", "trace_id": "c", "data": {}})
    assert check_trace(events, {})[-1]["status"] == "fail"


async def test_incomplete_output_is_not_shown_as_successful_completion(tmp_path):
    from dynamic_graph import EngineConfig, ExecutionPolicy, RunResult

    from karen import IntentRecognizer, IntentSession, Karen

    class IncompleteEngine:
        config = EngineConfig(runs_dir=tmp_path / "runs")

        def list_capabilities(self):
            return []

        async def run(self, **kwargs):
            return RunResult(
                run_id=uuid4().hex,
                request_id=kwargs["goal"].request_id,
                execution_status="COMPLETED",
                output_complete=False,
                outputs={"answer": "partial"},
            )

    observer = Observer(tmp_path / "observability")
    await observer.start()
    from intent_helpers import TaskIntentModel

    model = TaskIntentModel(
        [
            {
                "decision": {
                    "outcome": "ready",
                    "goal": {"objective": "example", "success_criteria": ["完整回答"]},
                }
            }
        ]
    )
    agent = Karen(
        intent=IntentRecognizer(model, observer=observer),
        engine=IncompleteEngine(),
        observer=observer,
    )
    try:
        turn = await agent.advance(
            IntentSession(timezone="UTC"), "example", policy=ExecutionPolicy()
        )
        assert turn.result.execution_status == "COMPLETED" and not turn.result.output_complete
    finally:
        await observer.close()
    assert TraceStore(observer.root_dir).tasks()["tasks"][0]["outcome"] == "INCOMPLETE"


def test_readonly_http_server_and_host_validation(tmp_path):
    server = create_server(tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base + "/") as response:
            page = response.read().decode()
            assert "运行观测" in page
            assert "textContent" in page and "innerHTML" not in page
            assert response.headers["Cache-Control"] == "no-store"
        with opener.open(base + "/api/tasks") as response:
            assert json.load(response)["tasks"] == []
        for path, headers, expected in [
            ("/api/trace?id=../../secret", {}, 400),
            ("/", {"Host": "malicious.example"}, 403),
            ("/unknown", {}, 404),
        ]:
            with pytest.raises(urllib.error.HTTPError) as error:
                opener.open(urllib.request.Request(base + path, headers=headers))
            assert error.value.code == expected
        with pytest.raises(urllib.error.HTTPError) as error:
            opener.open(urllib.request.Request(base + "/api/tasks", data=b"{}"))
        assert error.value.code == 403
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize("failure", [ConnectionResetError, BrokenPipeError, RuntimeError])
@pytest.mark.parametrize("write_number", [1, 2], ids=["headers", "body"])
@pytest.mark.parametrize("path", ["/api/tasks", "/unknown"])
def test_http_disconnects_do_not_interrupt_service(
    tmp_path, monkeypatch, failure, write_number, path,
):
    server = create_server(tmp_path, port=0)
    errors = []
    monkeypatch.setattr(server, "handle_error", lambda *args: errors.append(True))
    original_write = socketserver._SocketWriter.write
    writes = 0

    def interrupted_write(writer, data):
        nonlocal writes
        if writer._sock.getsockname() == server.server_address:
            writes += 1
            if writes == write_number:
                raise failure("simulated response interruption")
        return original_write(writer, data)

    monkeypatch.setattr(socketserver._SocketWriter, "write", interrupted_write)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(server.server_address, timeout=2) as client:
            client.sendall(
                f"GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{server.server_port}\r\n\r\n".encode()
            )
            # Read until the interrupted request is closed by the server.
            while client.recv(65536):
                pass
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://127.0.0.1:{server.server_port}/api/tasks", timeout=2) as response:
            assert json.load(response)["tasks"] == []
        # Expected transport disconnects are quiet; unrelated errors remain visible.
        assert errors == ([True] if failure is RuntimeError else [])
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


async def test_workflow_jobs_are_independent_linked_and_interrupted_if_process_closed(tmp_path):
    observer = Observer(tmp_path/'observability')
    await observer.start()
    task_id, job_id = uuid4().hex, uuid4().hex
    with observer.span('turn', trace_id=task_id, request_id='workflow-source'):
        observer.emit('turn.input', data={'text': 'Prepare report'})
        observer.emit('workflow.submission', data={'job_id': job_id, 'state': 'queued', 'pid': 999999999})
    with observer.span('workflow.job', trace_id=uuid4().hex, request_id='workflow-source', source_trace_id=task_id, job_id=job_id):
        observer.emit('workflow.job', data={'state': 'running', 'pid': 999999999})
        observer.emit('workflow.validation', data={'status': 'candidate', 'reason': 'acceptance_unknown'})
        # Simulate a missing terminal job state (e.g. an interrupted writer).
    await observer.close()
    listing = TraceStore(observer.root_dir).tasks()
    assert len(listing['tasks']) == 1 and listing['tasks'][0]['status'] == 'ok'
    # The finished span without a success state cannot imply a successful save.
    assert listing['workflows']['jobs'][0]['state'] == 'failed'
    detail = TraceStore(observer.root_dir).trace(task_id)
    assert any(e['event_type'] == 'workflow.validation' for e in detail['events'])
    assert 'workflow.saved' not in {e['event_type'] for e in detail['events']}
    view = TraceStore(observer.root_dir).workflows([{
        'timestamp_utc': '2026-10-24T00:00:00Z', 'event_type': 'workflow.submission',
        'data': {'job_id': uuid4().hex, 'state': 'queued', 'pid': 999999999}, 'trace_id': task_id,
    }])
    assert view['jobs'][0]['state'] == 'interrupted_unknown'


def test_trace_timing_separates_clarification_gaps_and_rerank_retries(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    first, second, unrelated, background = [uuid4().hex for _ in range(4)]

    def event(trace, time, kind, stage, **extra):
        return {"trace_id": trace, "timestamp_utc": "2026-11-05T" + time + "+00:00",
                "event_type": kind, "stage": stage, "data": {}, **extra}

    records = [
        event(first, "02:31:30", "input.received", "input"),
        event(first, "02:31:32", "span.started", "turn", request_id="request"),
        event(first, "02:31:38", "span.started", "memory.recall.rank", span_id="rank1"),
        event(first, "02:32:04", "model.error", "model.call", span_id="call1"),
        event(first, "02:32:53", "memory.degraded", "memory.recall.rank", span_id="rank1"),
        event(first, "02:32:53", "span.finished", "memory.recall.rank", span_id="rank1",
              duration_ms=75000, status="ok"),
        event(first, "02:32:54", "span.finished", "turn", request_id="request",
              data={"outcome": "needs_clarification"}),
        event(background, "02:32:58", "memory.indexed", "memory.index",
              request_id="request", source_trace_id=first),
        event(unrelated, "02:35:00", "input.received", "input"),
        event(unrelated, "02:35:01", "span.started", "turn", request_id="other"),
        event(second, "02:44:02", "input.received", "input"),
        event(second, "02:44:03", "span.started", "turn", request_id="request"),
        event(second, "02:44:08", "span.started", "memory.recall.rank", span_id="rank2"),
        event(second, "02:45:23", "span.finished", "memory.recall.rank", span_id="rank2",
              duration_ms=74871, status="ok"),
        event(second, "02:46:46", "span.finished", "turn", request_id="request",
              data={"outcome": "COMPLETED"}),
    ]
    for trace in [first, second, unrelated, background]:
        (traces / f"{trace}.jsonl").write_text("".join(
            json.dumps(e) + "\n" for e in records if e["trace_id"] == trace
        ))
    for selected in [first, second]:
        timing = TraceStore(tmp_path).trace(selected)["timing"]
        assert timing["clarification_waits"] == [{
            "trace_id": first, "start_utc": "2026-11-05T02:32:54+00:00",
            "end_utc": "2026-11-05T02:44:02+00:00", "duration_ms": 668000,
        }]
        assert [r["duration_ms"] for r in timing["reranking"]] == [75000, 74871]
        assert [r["status"] for r in timing["reranking"]] == ["degraded", "ok"]


def test_trace_timing_does_not_invent_end_for_unanswered_clarification():
    from karen.observability.viewer import trace_timing

    event = {"trace_id": "turn", "request_id": "request", "stage": "turn",
             "event_type": "span.finished", "timestamp_utc": "2026-11-05T02:32:54+00:00",
             "data": {"outcome": "needs_clarification"}}
    timing = trace_timing([event])
    assert timing["clarification_waits"][0]["end_utc"] is None
    assert timing["clarification_waits"][0]["duration_ms"] is None
    assert timing["reranking"] == []


def test_task_trace_links_restarted_conversation_but_not_unrelated_tasks(tmp_path):
    root = tmp_path / "observability"
    (root / "traces").mkdir(parents=True)
    selected = None
    for index, (task, process, conversation) in enumerate([
        ("shared", "p1", "saved"), ("shared", "p1", None),
        ("shared", "p2", "unsaved"), ("other", "p1", "saved"), ("shared", "p2", "saved"),
    ]):
        trace = uuid4().hex
        selected = selected or trace
        event = {"trace_id": trace, "task_id": task, "process_session_id": process,
                 "conversation_id": conversation, "request_id": f"request{index}", "span_id": "s", "stage": "turn",
                 "event_type": "span.started", "timestamp_utc": "2026-11-06T00:00:00+00:00"}
        (root / "traces" / f"{trace}.jsonl").write_text(json.dumps(event) + "\n")
        run = tmp_path / "runs" / uuid4().hex
        run.mkdir(parents=True)
        (run / "goal.json").write_text(json.dumps({"request_id": f"request{index}"}))
    detail = TraceStore(root).trace(selected)
    assert detail["task_id"] == "shared"
    assert {e["request_id"] for e in detail["events"]} == {"request0", "request1", "request4"}
    assert {r["goal"]["request_id"] for r in detail["runs"]} == {"request0", "request1", "request4"}


async def test_managed_round_ids_reach_karen_trace_and_link_followups(tmp_path):
    from types import SimpleNamespace

    from intent_helpers import ClarityAwareModel
    from test_input_routing import reply, routing

    from karen import IntentRecognizer, IntentSession, Karen
    from karen.task import TaskManager

    observer = Observer(tmp_path)
    await observer.start()
    model = ClarityAwareModel([
        routing("respond", types=["question"]), reply("第一轮回答"),
        routing("respond", types=["question"], relation="continue"), reply("第二轮回答"),
    ])
    manager = TaskManager(Karen(intent=IntentRecognizer(model, observer=observer),
                                engine=SimpleNamespace(), observer=observer), observer=observer)
    task = manager.submit("初始问题", IntentSession())
    await manager.drain()
    manager.submit("继续追问", IntentSession(), task_id=task.task_id)
    await manager.drain()
    await manager.close()
    await observer.close()
    detail = TraceStore(tmp_path).trace(task.turns[0].event.turn.trace_id)
    inputs = [e for e in detail["events"] if e["event_type"] == "turn.input"]
    assert {e["task_id"] for e in inputs} == {task.task_id}
    assert {e["turn_id"] for e in inputs} == {r.turn_id for r in task.turns}
    assert len({e["request_id"] for e in inputs}) == 2


async def test_quoted_task_history_requires_unique_executed_match(tmp_path):
    from dynamic_graph import GoalSpec

    observer = Observer(tmp_path / "observability")
    await observer.start()
    shared = "为测试项目生成可阅读的代码和使用说明"
    distinguishing = "在临时目录下创建工程并写入 README 文档"
    try:
        for task_id, text in [
            ("ca11ab1e", shared),
            ("ca11ab1f", f"{shared}，{distinguishing}"),
        ]:
            request_id, run_id = uuid4().hex, uuid4().hex
            run = tmp_path / "runs" / run_id
            run.mkdir(parents=True)
            (run / "goal.json").write_text(GoalSpec(
                request_id=request_id, objective=text,
            ).model_dump_json())
            with observer.span("turn", trace_id=uuid4().hex, task_id=task_id, request_id=request_id):
                observer.emit("input.received", data={"text": text})
                observer.emit("execution.result", data={"run_id": run_id})
        with observer.span("turn", trace_id=uuid4().hex, task_id="ca11ab10", request_id=uuid4().hex):
            observer.emit("input.received", data={"text": distinguishing})
    finally:
        await observer.close()

    store = TraceStore(observer.root_dir)
    assert store.task_execution(excerpts=[shared]) is None
    selected = store.task_execution(excerpts=[shared, distinguishing])
    assert selected["task_id"] == "ca11ab1f"
    assert distinguishing in selected["goal"]["objective"]


def test_observation_polling_only_parses_new_events_and_limits_first_page(tmp_path, monkeypatch):
    root = tmp_path / "observability"
    traces = root / "traces"
    traces.mkdir(parents=True)
    ids = [uuid4().hex for _ in range(12)]
    for index, trace_id in enumerate(ids):
        event = {
            "trace_id": trace_id, "stage": "turn", "event_type": "span.started",
            "timestamp_utc": f"2026-11-15T00:{index:02d}:00Z",
        }
        (traces / f"{trace_id}.jsonl").write_text(json.dumps(event) + "\n")

    parsed = []
    parse_event = TraceStore._parse_event

    def track(line):
        parsed.append(line)
        return parse_event(line)

    monkeypatch.setattr(TraceStore, "_parse_event", staticmethod(track))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    with background_server(root, port=0) as server:
        base = f"http://127.0.0.1:{server.server_port}"
        list_url = base + "/api/tasks?limit=10"
        detail_url = base + "/api/trace?id=" + ids[-1]

        def get(url, tag=None):
            headers = {"If-None-Match": tag} if tag else {}
            with opener.open(urllib.request.Request(url, headers=headers), timeout=3) as response:
                return json.load(response), response.headers["ETag"]

        def get_updated(url, tag):
            deadline = time.monotonic() + 3
            while True:
                try:
                    return get(url, tag)
                except urllib.error.HTTPError as error:
                    if error.code != 304 or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)

        first, list_tag = get(list_url)
        assert [task["trace_id"] for task in first["tasks"]] == ids[-1:-11:-1]
        assert first["has_more"]
        _, detail_tag = get(detail_url)
        parsed.clear()
        from karen.observability import viewer

        with monkeypatch.context() as patch:
            def unexpected_scan(*args, **kwargs):
                pytest.fail("An unchanged observation request enumerated files")

            patch.setattr(viewer.os, "scandir", unexpected_scan)
            for url, tag in [(list_url, list_tag), (detail_url, detail_tag)]:
                with pytest.raises(urllib.error.HTTPError) as error:
                    get(url, tag)
                assert error.value.code == 304
        assert parsed == []

        task_path = traces / f"{ids[-1]}.jsonl"
        with task_path.open("a") as handle:
            handle.write(json.dumps({
                **event, "event_type": "span.finished", "status": "ok",
            }) + "\n")
        updated, updated_list_tag = get_updated(list_url, list_tag)
        assert updated_list_tag != list_tag
        assert updated["tasks"][0]["status"] == "ok"
        assert len(parsed) == 1
        detail, updated_detail_tag = get_updated(detail_url, detail_tag)
        assert updated_detail_tag != detail_tag
        assert detail["events"][-1]["event_type"] == "span.finished"
        # Files written by the execution engine may appear after the server starts.
        run = tmp_path / "runs" / uuid4().hex
        run.mkdir(parents=True)
        (run / "goal.json").write_text("{}")
        _, run_detail_tag = get_updated(detail_url, updated_detail_tag)
        assert run_detail_tag != updated_detail_tag
        with pytest.raises(urllib.error.HTTPError) as error:
            get(list_url, updated_list_tag)
        assert error.value.code == 304

        expanded, _ = get(base + "/api/tasks?limit=20", list_tag)
        assert len(expanded["tasks"]) == 12
        assert not expanded["has_more"]


def test_background_traces_do_not_crowd_out_first_task_page(tmp_path):
    traces = tmp_path / "traces"
    traces.mkdir()
    task_id = uuid4().hex
    event = {
        "event_type": "span.started", "stage": "turn",
        "timestamp_utc": "2026-11-15T00:00:00Z",
    }
    (traces / f"{task_id}.jsonl").write_text(json.dumps(event) + "\n")
    background = json.dumps({**event, "stage": "memory.persist"}) + "\n"
    for index in range(300):
        (traces / f"{index:032x}.jsonl").write_text(background)
    store = TraceStore(tmp_path)
    assert store.tasks()["tasks"] == []
    assert [task["trace_id"] for task in store.tasks(limit=10)["tasks"]] == [task_id]
