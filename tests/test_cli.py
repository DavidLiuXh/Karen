import asyncio
import errno
import io
import json
import os
import pty
import select
import shlex
import signal
import socket
import subprocess
import sys
import termios
import threading
import time
from contextlib import contextmanager
from http.client import HTTPConnection
from zoneinfo import ZoneInfoNotFoundError

import pytest
from dynamic_graph import FakeModelClient, RunResult
from intent_helpers import NewTaskRouter

from karen import IntentSession, TaskTurn, cli
from karen.model.response import format_result


class MemoryStub:
    async def start(self):
        pass

    async def close(self):
        pass


@pytest.fixture(autouse=True)
def local_memory_only(monkeypatch, tmp_path):
    task_store = cli.TaskStore
    monkeypatch.setattr(cli, "TaskStore", lambda _root: task_store(tmp_path / "cli-tasks"))
    monkeypatch.setattr(cli, "create_schedules", lambda *args: None)
    monkeypatch.setattr(cli, "create_workflows", lambda *args: None)
    monkeypatch.setattr(cli, "create_memory", lambda model, **kwargs: MemoryStub())
    monkeypatch.setattr(cli, "create_observer", lambda: cli.Observer())




class DisplayAgent:
    intent = NewTaskRouter()
    def record_response(self, session, text, **kwargs):
        return ()


@pytest.mark.asyncio
async def test_read_input_reuses_history_for_interactive_prompts(monkeypatch):
    sessions = []

    class Prompt:
        def __init__(self, *, history):
            sessions.append(history)

        async def prompt_async(self, prompt):
            return "用户输入"

    stdin = io.StringIO()
    monkeypatch.setattr(stdin, "isatty", lambda: True)
    monkeypatch.setattr(cli.sys, "stdin", stdin)
    monkeypatch.setattr(cli, "PromptSession", Prompt)

    assert await cli.read_input() == "用户输入"
    assert await cli.read_input() == "用户输入"
    assert len(sessions) == 2
    assert sessions[0] is sessions[1]


@pytest.mark.parametrize("tty,term,json_output", [
    (False, "xterm", False),
    (True, "dumb", False),
    (True, "xterm", True),
])
def test_display_response_preserves_raw_output(monkeypatch, tty, term, json_output):
    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: tty)
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("TERM", term)
    text = '{"answer": "**原始回答**"}' if json_output else "# 标题\n\n**回答**"

    cli.display_response(text, json_output=json_output)

    assert output.getvalue() == ("" if json_output else "Karen：") + text + "\n"


def test_display_response_renders_markdown_in_terminal(monkeypatch):
    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "60")
    text = "**北京天气**\n\n- 明天有风\n\n```python\nprint('hello')\n```"

    cli.display_response(text)

    rendered = output.getvalue()
    assert "Karen" in rendered
    assert "北京天气" in rendered and "明天有风" in rendered and "hello" in rendered
    assert "**" not in rendered and "```" not in rendered


@pytest.mark.parametrize("state", ["等待回复", "已完成", "失败"])
def test_terminal_task_header_preserves_reply_and_respects_no_color(monkeypatch, state):
    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("NO_COLOR", "1")

    cli.display_response(f"[abc123 · {state}]\n**回答**含有 [red] 普通文本")

    rendered = output.getvalue()
    assert f"[abc123 · {state}]" in rendered
    assert "回答" in rendered and "[red]" in rendered
    assert all(code not in rendered for code in ("\x1b[31m", "\x1b[32m", "\x1b[33m", "\x1b[35m"))


@pytest.mark.parametrize("arguments,port", [([], None), (["--observe"], 8765),
                                            (["--observe", "8766"], 8766)])
def test_cli_observation_parameter(monkeypatch, arguments, port):
    calls = []

    async def converse(**kwargs):
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(cli, "converse", converse)
    monkeypatch.setattr(sys, "argv", ["karen", "--timezone", "UTC", "--json", *arguments])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 0
    assert calls == [{"json_output": True, "timezone": "UTC", "observe_port": port}]


@pytest.mark.parametrize("port", ["0", "-1", "65536", "not-a-port"])
def test_cli_rejects_invalid_observation_ports(monkeypatch, port):
    monkeypatch.setattr(sys, "argv", ["karen", f"--observe={port}"])
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    assert stopped.value.code == 2


def observation_get(port, path):
    connection = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


@pytest.mark.parametrize("ending", ["exit", "eof", "cancel", "memory_failure", "memory_close_failure"])
async def test_observation_serves_current_records_and_closes_with_conversation(
    tmp_path, monkeypatch, capsys, ending
):
    observer = cli.Observer(tmp_path / "observability")
    monkeypatch.setattr(cli, "create_observer", lambda: observer)
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    servers, closed = [], []
    actual_background_server = cli.background_server

    @contextmanager
    def capture_server(root, *, port):
        with actual_background_server(root, port=port) as server:
            servers.append(server)
            yield server

    class Memory(MemoryStub):
        async def start(self):
            if ending == "memory_failure":
                raise OSError("test initialization failure")

        async def close(self):
            # The server stays available while normal persistence drains.
            status, _ = await asyncio.to_thread(observation_get, servers[0].server_port, "/")
            assert status == 200
            closed.append(True)
            if ending == "memory_close_failure":
                raise cli.PersistenceError("test persistence failure")

    async def read_input():
        port = servers[0].server_port
        status, html = await asyncio.to_thread(observation_get, port, "/")
        assert status == 200 and b"<html" in html.lower()
        with observer.span("input"):
            observer.emit("input.received", data={"text": "本次运行的新交互"})
        async with asyncio.timeout(2):
            while True:
                status, body = await asyncio.to_thread(observation_get, port, "/api/tasks")
                if json.loads(body)["tasks"]:
                    break
                await asyncio.sleep(0.01)
        assert status == 200
        assert json.loads(body)["tasks"][0]["input"] == "本次运行的新交互"
        if ending == "eof":
            raise EOFError
        if ending == "cancel":
            raise asyncio.CancelledError
        return "/exit"

    monkeypatch.setattr(cli, "background_server", capture_server)
    monkeypatch.setattr(cli, "create_memory", lambda *args, **kwargs: Memory())
    monkeypatch.setattr(cli, "read_input", read_input)
    if ending == "cancel":
        with pytest.raises(asyncio.CancelledError):
            await cli.converse(timezone="UTC", observe_port=0)
    elif ending == "memory_close_failure":
        with pytest.raises(cli.PersistenceError):
            await cli.converse(timezone="UTC", observe_port=0)
    else:
        assert await cli.converse(timezone="UTC", observe_port=0) == (
            1 if ending == "memory_failure" else 0
        )
    assert closed == ([] if ending == "memory_failure" else [True])
    port = servers[0].server_port
    assert f"http://127.0.0.1:{port}/" in capsys.readouterr().err
    with socket.socket() as probe:
        assert probe.connect_ex(("127.0.0.1", port)) != 0
    assert not any(t.name == "karen-observation-server" for t in threading.enumerate())


async def test_observation_port_conflict_aborts_startup_and_keeps_existing_listener(
    tmp_path, monkeypatch, capsys
):
    from karen.observability.viewer import background_server

    observer = cli.Observer(tmp_path / "observability")
    monkeypatch.setattr(cli, "create_observer", lambda: observer)
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())

    def unexpected_memory(*args, **kwargs):
        pytest.fail("Conversation must not start without the requested observation server")

    monkeypatch.setattr(cli, "create_memory", unexpected_memory)
    with background_server(tmp_path / "other-observability", port=0) as existing:
        assert await cli.converse(timezone="UTC", observe_port=existing.server_port) == 1
        assert observation_get(existing.server_port, "/")[0] == 200
    assert "可能已被占用" in capsys.readouterr().err


async def test_without_observe_keeps_recording_without_starting_http_server(tmp_path, monkeypatch):
    observer = cli.Observer(tmp_path / "observability")
    monkeypatch.setattr(cli, "create_observer", lambda: observer)
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())

    def unexpected_server(*args, **kwargs):
        pytest.fail("HTTP server must be opt-in")

    async def read_input():
        with observer.span("input"):
            observer.emit("input.received", data={"text": "recorded without HTTP"})
        return "/exit"

    monkeypatch.setattr(cli, "background_server", unexpected_server)
    monkeypatch.setattr(cli, "read_input", read_input)
    assert await cli.converse(timezone="UTC") == 0
    assert any("recorded without HTTP" in p.read_text()
               for p in (observer.root_dir / "traces").glob("*.jsonl"))


@pytest.mark.parametrize(("mode", "flag", "kib", "rerank_thinks"), [
    (None, None, None, False), ("on", None, None, True), ("off", None, None, False),
    ("invalid", None, None, False), ("on", "off", 96, False), ("off", "on", 160, True),
])
@pytest.mark.parametrize(("cache_mode", "cache_enabled"), [(None, True), ("off", False)])
async def test_cli_uses_thinking_for_decisions_and_nonthinking_for_memory(
    monkeypatch, mode, flag, kib, rerank_thinks, cache_mode, cache_enabled,
):
    if cache_mode is None:
        monkeypatch.delenv("KAREN_RESEARCH_PAGE_PREFIX_CACHE", raising=False)
    else:
        monkeypatch.setenv("KAREN_RESEARCH_PAGE_PREFIX_CACHE", cache_mode)
    if mode is None:
        monkeypatch.delenv("KAREN_MEMORY_RERANK_THINKING", raising=False)
    else:
        monkeypatch.setenv("KAREN_MEMORY_RERANK_THINKING", mode)
    if cache_mode is None:
        monkeypatch.delenv("KAREN_FINAL_EVIDENCE_HANDOFF", raising=False)
    else:
        monkeypatch.setenv("KAREN_FINAL_EVIDENCE_HANDOFF", cache_mode)
    clients, memory_models, agents, rerank_models, rerank_budgets = [], [], [], [], []

    def client(*, thinking=True, reasoning_effort="low", cache_research_page_prefix=False):
        model = FakeModelClient()
        model.cache_research_page_prefix = cache_research_page_prefix
        model.metadata = {"thinking": thinking, "reasoning_effort": reasoning_effort if thinking else None}
        clients.append(model)
        return model

    def memory(model, **kwargs):
        memory_models.append(model)
        rerank_models.append(kwargs["rerank_model"])
        rerank_budgets.append(kwargs["rerank_input_bytes"])
        return MemoryStub()

    actual_karen = cli.Karen

    def agent(**kwargs):
        value = actual_karen(**kwargs)
        agents.append(value)
        return value

    async def end_input():
        raise EOFError

    monkeypatch.setattr(cli, "deepseek_client", client)
    monkeypatch.setattr(cli, "create_memory", memory)
    monkeypatch.setattr(cli, "Karen", agent)
    monkeypatch.setattr(cli, "read_input", end_input)
    assert await cli.converse(rerank_thinking=flag, rerank_input_kib=kib) == 0
    assert rerank_budgets == [None if kib is None else kib * 1024]
    assert len(clients) == 3
    assert [c.cache_research_page_prefix for c in clients] == [cache_enabled, False, False]
    assert agents[0].intent.model.client is clients[0]
    assert agents[0].intent.model.metadata["thinking"] is True
    assert memory_models[0].client is clients[2]
    assert agents[0].engine.config.max_output_tokens == 32768
    assert agents[0].engine.models.planner.model.client is clients[1]
    assert agents[0].engine.models.planner.lookup_model is memory_models[0]
    assert clients[1].metadata["reasoning_effort"] == "medium"
    assert isinstance(agents[0].engine.models.worker, cli.KarenWorkerModel)
    assert agents[0].engine.models.worker.pack_final_evidence is cache_enabled
    assert agents[0].engine.models.worker.model is agents[0].intent.model
    assert rerank_models[0] is (agents[0].intent.model if rerank_thinks else memory_models[0])
    assert rerank_models[0].metadata["thinking"] is rerank_thinks
    assert rerank_models[0].metadata["reasoning_effort"] == ("low" if rerank_thinks else None)
    assert memory_models[0].metadata["thinking"] is False


@pytest.mark.parametrize("api_key", [None, "test-key"])
@pytest.mark.parametrize("deepseek_key", ["", "deepseek-test-key"])
async def test_cli_registers_and_authorizes_all_available_tools(
    monkeypatch, capsys, api_key, deepseek_key
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", deepseek_key)
    if api_key is None:
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    else:
        monkeypatch.setenv("TAVILY_API_KEY", api_key)
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    agents = []
    actual_karen = cli.Karen

    def capture_agent(**kwargs):
        agent = actual_karen(**kwargs)
        agents.append(agent)
        return agent

    def end_input(prompt):
        raise EOFError

    monkeypatch.setattr(cli, "Karen", capture_agent)
    monkeypatch.setattr("builtins.input", end_input)
    assert await cli.converse() == 0
    from karen.capabilities import all_capabilities_policy

    policy = all_capabilities_policy(agents[0].engine)
    expected_tools = {
        "file.read_text@1.0.0",
        "file.verify_text_sha256@1.0.0",
        "file.verify_html@1.0.0",
        "file.verify_html@1.1.0",
        "github.render_daily_trending@1.0.0",
        "file.read_text_range@1.0.0",
        "file.write_text@1.0.0",
        "file.edit_text@1.0.0",
        "file.create_directory@1.0.0",
        "git.clone@1.0.0",
        "browser.open_local_page@1.0.0",
        "browser.open_urls@1.0.0",
        "web.read_page@1.0.0",
        "web.read_page@1.1.0",
        "file.download_public_pdfs@1.0.0",
        "runs.read_artifacts@1.0.0",
    }
    if api_key:
        expected_tools.add("tavily.search@1.0.0")
    if deepseek_key:
        expected_tools.update({"deepseek.search@1.0.0", "deepseek.fetch@1.0.0"})
        expected_tools.add("deepseek.fetch_search_results@1.0.0")
        expected_tools.update({
            "deepseek.search_followup@1.0.0", "deepseek.search_followup@1.1.0",
            "deepseek.search@1.1.0",
        })
        expected_tools.update({"deepseek.fetch_search_results@1.1.0",
                               "deepseek.fetch_research_evidence@1.0.0",
                               "deepseek.fetch_research_evidence@1.1.0"})
    assert set(policy.allowed_tools) == expected_tools
    fixed_tools = {"file.verify_html@1.0.0", "file.verify_html@1.1.0", "github.render_daily_trending@1.0.0"}
    assert not fixed_tools & set(agents[0]._execution_policy().allowed_tools)
    assert fixed_tools <= set(agents[0]._execution_policy(workflow_tools=True).allowed_tools)
    assert set(policy.allowed_side_effect_tools) == {
        "file.download_public_pdfs@1.0.0",
        "file.write_text@1.0.0",
        "file.edit_text@1.0.0",
        "file.create_directory@1.0.0",
        "git.clone@1.0.0",
        "browser.open_local_page@1.0.0",
        "browser.open_urls@1.0.0",
    }
    assert len(policy.allowed_reducers) == 3
    output = capsys.readouterr().out
    assert ("未配置 TAVILY_API_KEY" in output) == (api_key is None)
    assert "test-key" not in output


def test_readable_result_includes_public_source_and_delivery_limitation():
    result = RunResult(
        run_id="test-run",
        execution_status="COMPLETED",
        output_complete=True,
        outputs={
            "answer": "HTML 已保存到 /tmp/github.html，并已请求浏览器打开。",
            "evidence": [{"source": "https://github.com/trending", "text": "共 15 个仓库"}],
            "limitations": [{"description": "仅确认打开请求已发出。"}],
        },
    )
    displayed = format_result(result)
    assert "HTML 已保存到 /tmp/github.html" in displayed
    assert "https://github.com/trending" in displayed
    assert "仅确认打开请求已发出。" in displayed
    assert "execution_status" not in displayed and "test-run" not in displayed


@pytest.mark.parametrize(
    "status,complete,expected",
    [
        ("FAILED", False, "任务执行失败"),
        ("CANCELLED", False, "本轮已取消"),
        ("COMPLETED", False, "执行已结束，但结果不完整"),
    ],
)
def test_unsuccessful_result_labels_partial_answer_and_diagnostics(status, complete, expected):
    result = RunResult(
        run_id="test-run",
        execution_status=status,
        output_complete=complete,
        outputs={"answer": "已完成部分抓取。"},
        diagnostics=[{"code": "TOOL_FAILED", "phase": "execution", "message": "文件写入失败。"}],
    )
    displayed = format_result(result)
    assert displayed.startswith(expected)
    assert "部分回答" in displayed
    assert "已完成部分抓取。" in displayed
    assert "TOOL_FAILED" in displayed and "文件写入失败。" in displayed


def test_custom_result_fields_are_preserved():
    result = RunResult(
        run_id="test-run",
        execution_status="COMPLETED",
        output_complete=True,
        outputs={"draft": "中文邮件草稿", "repositories": [{"name": "example/repo"}]},
    )
    displayed = format_result(result)
    assert "draft：\n中文邮件草稿" in displayed
    assert "repositories" in displayed and "example/repo" in displayed


@pytest.mark.parametrize("json_output", [False, True])
async def test_conversation_displays_readable_answer_or_full_json(monkeypatch, capsys, json_output):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    inputs = iter(["写邮件", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    result = RunResult(
        run_id="test-run",
        execution_status="COMPLETED",
        output_complete=True,
        outputs={"answer": "中文邮件草稿", "evidence": [], "limitations": []},
        diagnostics=[{
            "code": "NO_DATA_DEPENDENCY", "phase": "validation", "severity": "warning",
            "message": "Control-only dependencies are preserved",
        }],
    )

    class CompletedAgent(DisplayAgent):
        async def advance(self, session, user_input, **kwargs):
            assert session.timezone == "America/New_York"
            return TaskTurn(IntentSession(), result)

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: CompletedAgent())
    assert await cli.converse(json_output=json_output, timezone="America/New_York") == 0
    output = capsys.readouterr().out
    if json_output:
        assert next(json.loads(line)["result"] for line in output.splitlines()
                    if json.loads(line).get("type") == "task") == result.model_dump(mode="json")
    else:
        assert "中文邮件草稿" in output and "本轮完成" in output


async def test_invalid_cli_timezone_stops_before_model_initialization(capsys):
    assert await cli.converse(timezone="Not/A_Timezone") == 1
    assert "--timezone" in capsys.readouterr().out


async def test_failed_timezone_detection_requires_explicit_user_timezone(monkeypatch, capsys):
    def unavailable_timezone(**kwargs):
        raise ZoneInfoNotFoundError("local timezone unavailable")

    monkeypatch.setattr(cli, "IntentSession", unavailable_timezone)
    assert await cli.converse() == 1
    assert "请使用 --timezone" in capsys.readouterr().out


@pytest.mark.parametrize("first_status", ["COMPLETED", "FAILED", "CANCELLED"])
async def test_cli_continues_after_each_task(monkeypatch, capsys, first_status):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    inputs = iter(["第一项任务", "第二项任务", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    received = []

    class TwoTaskAgent(DisplayAgent):
        async def advance(self, session, user_input, **kwargs):
            received.append(user_input)
            first = len(received) == 1
            return TaskTurn(
                session,
                RunResult(
                    run_id="test-run",
                    execution_status=first_status if first else "COMPLETED",
                    output_complete=first_status == "COMPLETED" if first else True,
                    outputs={"answer": "第一项任务结果" if first else "第二项任务结果"},
                ),
            )

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: TwoTaskAgent())
    assert await cli.converse() == (1 if first_status == "FAILED" else 0)
    assert received == ["第一项任务", "第二项任务"]
    output = capsys.readouterr().out
    assert "第一项任务结果" in output and "第二项任务结果" in output


async def test_cli_returns_last_task_failure_code_on_exit(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    inputs = iter(["执行任务", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))

    class FailedAgent(DisplayAgent):
        async def advance(self, session, user_input, **kwargs):
            return TaskTurn(session, RunResult(run_id="test-run", execution_status="FAILED"))

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: FailedAgent())
    assert await cli.converse() == 1


async def test_cancelled_console_read_does_not_join_blocked_input(monkeypatch):
    import asyncio
    import threading

    started = threading.Event()
    release = threading.Event()

    def blocked_input(prompt):
        started.set()
        release.wait()
        return "late input"

    monkeypatch.setattr("builtins.input", blocked_input)
    reading = asyncio.create_task(cli.read_input())
    try:
        for _ in range(100):
            if started.is_set():
                break
            await asyncio.sleep(0.005)
        assert started.is_set()
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reading, 0.2)
        assert not release.is_set()
    finally:
        release.set()


@pytest.mark.parametrize(
    "keystrokes",
    [
        "明天北京是否还有大错".encode() + b"\x7f" + "风".encode(),
        "明天北海".encode() + b"\x08" + "京是否还有大风".encode(),
        "明天北错错".encode() + b"\x7f\x7f" + "京是否还有大风".encode(),
        "明天北海是否还有大风".encode() + b"\x1b[D" * 7 + b"\x1b[3~" + "京".encode(),
    ],
)
def test_real_console_submits_edited_chinese_text(keystrokes):
    import os
    import pty
    import select
    import subprocess
    import sys
    import time

    master, slave = pty.openpty()
    process = subprocess.Popen(
        [
            sys.executable,
            "-u",
            "-c",
            "import asyncio, json; from karen.cli import read_input; "
            "print('RESULT=' + json.dumps(asyncio.run(read_input())), flush=True)",
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env={**os.environ, "TERM": "xterm", "LC_ALL": "en_US.UTF-8", "INPUTRC": os.devnull},
    )
    os.close(slave)
    output = b""
    deadline = time.monotonic() + 30

    def read_until(marker):
        nonlocal output
        while marker not in output:
            remaining = deadline - time.monotonic()
            assert remaining > 0 and select.select([master], [], [], remaining)[0], output
            output += os.read(master, 65536)

    try:
        read_until("❯".encode())
        deadline = time.monotonic() + 10  # Editing has its own budget after interpreter startup.
        os.write(master, keystrokes + b"\r")
        read_until(b"RESULT=")
        while b"\n" not in output.split(b"RESULT=", 1)[1]:
            assert select.select([master], [], [], 1)[0], output
            output += os.read(master, 65536)
        submitted = json.loads(output.split(b"RESULT=", 1)[1].splitlines()[0])
        assert submitted == "明天北京是否还有大风"
        assert process.wait(timeout=5) == 0
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        os.close(master)


def test_piped_input_remains_supported():
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import asyncio, json; from karen.cli import read_input; "
            "print('RESULT=' + json.dumps(asyncio.run(read_input())))",
        ],
        input="明天北京是否还有大风\n",
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert json.loads(result.stdout.split("RESULT=", 1)[1]) == "明天北京是否还有大风"


@pytest.fixture
def local_cli_script(tmp_path):
    """Exercise the real CLI lifecycle without models, memory data or external calls."""
    script = tmp_path / "console_cli.py"
    script.write_text(
        """
import asyncio
import json
import os
import sys
import termios
from pathlib import Path
from dynamic_graph import FakeModelClient
from karen import cli

def terminal_state():
    attrs = termios.tcgetattr(sys.stdin)
    return [*attrs[:6], [c[0] if isinstance(c, bytes) else c for c in attrs[6]]]

before = terminal_state()

class Memory:
    async def start(self):
        pass

    async def close(self):
        await asyncio.sleep(0.05)
        Path(os.environ['KAREN_TEST_PERSISTED']).write_text(json.dumps({'before': before, 'after': terminal_state()}))
        print('PERSISTENCE_COMPLETE', flush=True)

class WaitingAgent:
    async def advance(self, session, user_input, **kwargs):
        print('TASK_STARTED', flush=True)
        await asyncio.Event().wait()

task_store = cli.TaskStore
cli.TaskStore = lambda _root: task_store(Path(os.environ['KAREN_TEST_PERSISTED']).parent / 'cli-tasks')
cli.create_memory = lambda model, **kwargs: Memory()
cli.create_schedules = lambda *args: None
cli.create_observer = lambda: cli.Observer(
    Path(os.environ['KAREN_TEST_PERSISTED']).parent / 'observability'
) if '--observe' in sys.argv else cli.Observer()
cli.deepseek_client = lambda **kwargs: FakeModelClient()
cli.Karen = lambda **kwargs: WaitingAgent()
cli.main()
"""
    )
    return script, tmp_path / "persisted.txt"


@contextmanager
def terminal_command(command, *, extra_env):
    master, slave = pty.openpty()
    # Claim the controlling terminal so writing Ctrl+C exercises a real terminal signal.
    wrapper = (
        "import fcntl, os, sys, termios; "
        "fcntl.ioctl(0, termios.TIOCSCTTY, 0); os.execvp(sys.argv[1], sys.argv[1:])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", wrapper, *command],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        start_new_session=True,
        env={
            **os.environ,
            "TERM": "xterm",
            "LC_ALL": "en_US.UTF-8",
            "INPUTRC": os.devnull,
            **extra_env,
        },
    )
    os.close(slave)
    pending = b""

    def read_until(marker):
        nonlocal pending
        deadline = time.monotonic() + 10
        while marker not in pending:
            remaining = deadline - time.monotonic()
            assert remaining > 0 and select.select([master], [], [], remaining)[0], pending
            pending += os.read(master, 65536)
        end = pending.index(marker) + len(marker)
        received, pending = pending[:end], pending[end:]
        return received

    def wait_for_exit():
        nonlocal pending
        deadline = time.monotonic() + 5
        while process.poll() is None:
            assert time.monotonic() < deadline, pending
            # Drain the PTY: macOS can block shell exit while terminal output is pending.
            if select.select([master], [], [], 0.05)[0]:
                try:
                    pending += os.read(master, 65536)
                except OSError as exc:
                    if exc.errno != errno.EIO:
                        raise
        return process.returncode

    try:
        yield process, master, read_until, wait_for_exit
    finally:
        if process.poll() is None:
            process.kill()
        os.close(master)
        process.wait(timeout=5)


@pytest.mark.parametrize("exit_method", ["ctrl_c", "sigint", "task_ctrl_c", "eof", "exit"])
@pytest.mark.parametrize("observe", [False, True])
def test_cli_exit_restores_terminal_and_waits_for_persistence(local_cli_script, exit_method, observe):
    script, persisted = local_cli_script
    arguments = [sys.executable, "-u", str(script), "--timezone", "Asia/Shanghai"]
    if observe:
        # The public CLI requires a nonzero port. Reserve an available one for this subprocess.
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        arguments.extend(["--observe", str(port)])
    with terminal_command(
        arguments,
        extra_env={"KAREN_TEST_PERSISTED": str(persisted)},
    ) as (process, master, read_until, wait_for_exit):
        read_until("❯".encode())
        if observe:
            assert observation_get(port, "/")[0] == 200
        if exit_method == "task_ctrl_c":
            os.write(master, "执行测试任务\r".encode())
            read_until(b"TASK_STARTED")
        elif exit_method in {"ctrl_c", "sigint"}:
            os.write(master, "未提交的中文输入".encode())
        if exit_method == "sigint":
            process.send_signal(signal.SIGINT)
        elif exit_method == "eof":
            os.write(master, b"\x04")
        elif exit_method == "exit":
            os.write(master, b"/exit\r")
        else:
            os.write(master, b"\x03")
        read_until(b"PERSISTENCE_COMPLETE")
        assert wait_for_exit() == (0 if exit_method in {"eof", "exit"} else 130)
        state = json.loads(persisted.read_text())
        # macOS sets PENDIN when changing terminal modes; it is a kernel replay flag.
        for attrs in state.values():
            attrs[3] &= ~getattr(termios, "PENDIN", 0)
        assert state["after"] == state["before"]
        if observe:
            with socket.socket() as probe:
                assert probe.connect_ex(("127.0.0.1", port)) != 0


def test_shell_accepts_another_command_after_karen_ctrl_c(local_cli_script):
    script, persisted = local_cli_script
    with terminal_command(
        ["/bin/bash", "--noprofile", "--norc", "-i"],
        extra_env={"KAREN_TEST_PERSISTED": str(persisted), "PS1": "SHELL_READY> "},
    ) as (_, master, read_until, wait_for_exit):
        read_until(b"SHELL_READY> ")
        command = shlex.join([sys.executable, "-u", str(script), "--timezone", "Asia/Shanghai"])
        os.write(master, command.encode() + b"\r")
        read_until("❯".encode())
        os.write(master, "未提交的任务".encode() + b"\x03")
        read_until(b"PERSISTENCE_COMPLETE")
        read_until(b"SHELL_READY> ")
        # Split the marker so echoed command text cannot masquerade as execution.
        os.write(master, b"printf 'SHELL_%s\\n' INPUT_WORKS\r")
        read_until(b"SHELL_INPUT_WORKS\r\n")
        assert json.loads(persisted.read_text())["after"][3] & termios.ECHO
        read_until(b"SHELL_READY> ")
        os.write(master, b"exit\r")
        read_until(b"exit\r\n")
        assert wait_for_exit() == 0


def test_answer_preserves_requested_sources_and_material_limitations():
    answer = "来源：[天气预报](https://example.com/weather)。仅有上午预报，傍晚风力还无法确定。"
    result = RunResult(
        run_id="sources",
        execution_status="COMPLETED",
        output_complete=True,
        outputs={
            "answer": answer,
            "evidence": [{"source": "internal-event-id", "text": "raw"}],
            "limitations": [{"description": "INTERNAL_BUDGET_CODE"}],
        },
    )
    assert format_result(result) == answer


def test_evidence_and_limitations_remain_visible_without_an_answer():
    result = RunResult(
        run_id="fallback",
        execution_status="COMPLETED",
        output_complete=True,
        outputs={
            "evidence": [{"source": "https://example.com", "text": "找到部分资料"}],
            "limitations": [{"description": "仍缺傍晚预报"}],
        },
    )
    text = format_result(result)
    assert "https://example.com" in text and "仍缺傍晚预报" in text


@pytest.mark.parametrize("json_output", [False, True])
async def test_cli_displays_direct_reply_without_execution_result(monkeypatch, capsys, json_output):
    from karen.intent import InputRouting

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    inputs = iter(["我住在北京", "/exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(inputs))
    route = InputRouting(
        input_types=["information"], handling="respond", task_relation="new", reason="个人事实告知"
    )
    displayed = []

    class DirectAgent:
        async def advance(self, session, user_input, **kwargs):
            return TaskTurn(
                IntentSession(timezone="UTC", routing=route, reply="好的，了解了，你住在北京。")
            )

        def record_response(self, session, text, **kwargs):
            displayed.append(text)
            return ()

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: DirectAgent())
    assert await cli.converse(json_output=json_output, timezone="UTC") == 0
    output = capsys.readouterr().out
    if json_output:
        data = next(json.loads(line) for line in output.splitlines()
                    if json.loads(line).get("type") == "task")
        assert data["state"] == "completed" and data["answer"] == "好的，了解了，你住在北京。"
        assert "execution_status" not in data and "run_id" not in data
    else:
        assert "好的，了解了，你住在北京。" in output and "本轮完成" in output
    assert len(displayed) == 1 and "好的，了解了" in displayed[0]


@pytest.mark.parametrize("details,expected", [
    ({"reason_code": "TOOL_TRANSPORT_FAILED", "exception_type": "ConnectError"}, "连接或传输失败"),
    ({"reason_code": "TOOL_RESPONSE_INVALID"}, "无法解析的数据"),
    ({"reason_code": "TOOL_HTTP_ERROR", "http_status": 401}, "凭据或权限"),
    ({"reason_code": "TOOL_HTTP_ERROR", "http_status": 429}, "触发限流"),
    ({"reason_code": "TOOL_HTTP_ERROR", "http_status": 503}, "暂时不可用"),
    ({"reason_code": "TOOL_HTTP_ERROR", "http_status": 432}, "HTTP 432"),
    ({"reason_code": "TOOL_HTTP_ERROR", "http_status": "private-provider-value"}, "Registered tool failed"),
    ({}, "Registered tool failed"),
])
def test_tool_failure_presentation_explains_safe_cause_without_dumping_details(details, expected):
    result = RunResult(
        run_id="failed-search", execution_status="FAILED",
        diagnostics=[{"code": "TOOL_FAILED", "phase": "execution",
                      "message": "Registered tool failed",
                      "details": {**details, "internal_only": "private-diagnostic-value"}}],
    )
    text = format_result(result)
    assert expected in text and "任务执行失败" in text
    assert "private-diagnostic-value" not in text and "private-provider-value" not in text
    assert "ConnectError" not in text


async def test_unavailable_workflow_index_preserves_normal_conversation(monkeypatch, capsys):
    import sqlite3

    monkeypatch.setenv('TAVILY_API_KEY', 'test-key')
    monkeypatch.setattr(cli, 'deepseek_client', lambda **kwargs: FakeModelClient())
    inputs = iter(['Hello', '/exit'])
    monkeypatch.setattr('builtins.input', lambda prompt: next(inputs))

    class BrokenWorkflows:
        async def start(self):
            raise sqlite3.DatabaseError('unreadable index')

    class ReplyAgent(DisplayAgent):
        async def advance(self, session, text, **kwargs):
            return TaskTurn(session.model_copy(update={'reply': 'Hello'}))

    monkeypatch.setattr(cli, 'create_workflows', lambda *args: BrokenWorkflows())
    monkeypatch.setattr(cli, 'Karen', lambda **kwargs: ReplyAgent())
    assert await cli.converse(timezone='UTC') == 0
    assert 'Hello' in capsys.readouterr().out


def test_task_concurrency_option_is_forwarded(monkeypatch):
    captured = {}

    async def converse(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli, "converse", converse)
    monkeypatch.setattr(sys, "argv", ["karen", "--max-concurrent-tasks", "4", "--wechat"])
    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == 0
    assert captured["max_concurrent_tasks"] == 4 and captured["wechat"] is True


@pytest.mark.parametrize("channels", [[], ["--cli"], ["--wechat"], ["--cli", "--wechat"]])
def test_shared_weixin_tasks_requires_explicit_combined_mode(monkeypatch, channels):
    captured = {}

    async def converse(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr(cli, "converse", converse)
    monkeypatch.setattr(sys, "argv", ["karen", *channels, "--share-tasks-with-weixin"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    if len(channels) == 2:
        assert exc.value.code == 0 and captured["share_tasks_with_weixin"]
    else:
        assert exc.value.code == 2 and not captured


async def test_converse_opt_in_resumes_a_cli_task_through_weixin(monkeypatch, tmp_path):
    from test_p0_cross_channel import QUESTION, REPLY, REPORT, REQUEST, SOURCE, ResearchAgent
    from test_weixin_channel import Client, incoming

    from karen.channels import weixin
    from karen.channels.weixin.api import API_URL
    from karen.channels.weixin.auth import Credentials

    transport = Client()
    credential = Credentials("fake", "test-account", "owner", API_URL)
    model = FakeModelClient()
    calls = []

    class Agent(ResearchAgent):
        async def advance(self, session, text, **kwargs):
            calls.append((session, text, kwargs["task_id"]))
            return await super().advance(session, text, **kwargs)

    async def bind():
        return credential

    async def no_execution_tools(*args):
        return None

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: model)
    monkeypatch.setattr(cli, "register_execution_tools", no_execution_tools)
    monkeypatch.setattr(cli, "Karen", lambda **kwargs: Agent())
    monkeypatch.setattr(cli, "bind_weixin", bind)
    monkeypatch.setattr(weixin, "ILinkClient", lambda *args, **kwargs: transport)
    inputs = iter([REQUEST])

    async def first_input():
        text = next(inputs, None)
        if text is None:
            raise EOFError
        return text

    monkeypatch.setattr(cli, "read_input", first_input)
    assert await cli.converse(timezone="Asia/Shanghai") == 0
    _, _, task_id = calls[0]

    async def trigger_and_wait():
        await transport.batches.put({"msgs": [incoming(f"/reply {task_id} {REPLY}")]})
        async with asyncio.timeout(6):
            while not any(REPORT in item.get("text_item", {}).get("text", "")
                          for _, item, _ in transport.sent):
                await asyncio.sleep(0.01)
        return "/exit"

    monkeypatch.setattr(cli, "read_input", trigger_and_wait)
    assert await cli.converse(timezone="UTC", wechat=True, cli=True, share_tasks_with_weixin=True) == 0
    session, text, resumed_id = calls[-1]
    assert [x[1] for x in calls] == [REQUEST, REPLY]
    assert resumed_id == task_id and text == REPLY
    assert session.questions == (QUESTION,) and session.timezone == "Asia/Shanghai"
    assert session.user_context["reply_channel"] == "weixin" and not session.user_context.get("cli_file_deliveries")
    assert any(task_id in item["text_item"]["text"] and SOURCE in item["text_item"]["text"]
               for _, item, _ in transport.sent if "text_item" in item)


def test_task_concurrency_option_rejects_zero(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["karen", "--max-concurrent-tasks", "0"])
    with pytest.raises(SystemExit) as exit:
        cli.main()
    assert exit.value.code == 2


def test_inline_numbered_answer_is_split_into_readable_paragraphs():
    from types import SimpleNamespace

    from karen.model.response import format_task_event

    text = (
        "依据：1）第一条跨行\n仍属于第一条；2）第二条；3）第三条。\n\n"
        "```text\n例子：1）保留；2）保留。\n```\n\n"
        "行内示例 `例子：1）保留；2）保留。` 和单独的条款：1）保留。"
    )
    expected = text.replace(
        "依据：1）第一条跨行\n仍属于第一条；2）第二条；3）第三条。",
        "依据：\n\n1）第一条跨行\n仍属于第一条；\n\n2）第二条；\n\n3）第三条。",
    )
    result = RunResult(
        run_id="inline-list", execution_status="COMPLETED", output_complete=True,
        outputs={"answer": text},
    )
    assert format_result(result) == expected
    assert result.outputs["answer"] == text
    direct = SimpleNamespace(
        state="completed", error=None, turn=SimpleNamespace(result=None, response=text),
    )
    assert format_task_event(direct) == expected
    assert format_task_event(direct, json_output=True) == text


@pytest.mark.parametrize("mode", ["glow", "disabled", "failed"])
def test_terminal_prose_uses_optional_glow(monkeypatch, mode):
    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/test/glow")
    calls = []

    def render(command, **kwargs):
        calls.append(command)
        assert kwargs["input"] == "**正文**"
        assert command[-1] == "-" and "--pager=false" in command
        if mode == "failed":
            raise cli.subprocess.TimeoutExpired(command, 2)
        return cli.subprocess.CompletedProcess(command, 0, stdout="Glow output\n")

    monkeypatch.setattr(cli.subprocess, "run", render)
    cli.display_response("**正文**", use_glow=mode != "disabled")
    assert bool(calls) == (mode != "disabled")
    assert ("Glow output" in output.getvalue()) == (mode == "glow")
    if mode != "glow":
        assert "正文" in output.getvalue()


@pytest.mark.parametrize("no_color", [False, True])
def test_terminal_list_markers_and_wrapped_text_align(monkeypatch, no_color):
    import re

    output = io.StringIO()
    monkeypatch.setattr(output, "isatty", lambda: True)
    monkeypatch.setattr(sys, "stdout", output)
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.setenv("COLUMNS", "25")
    monkeypatch.delenv("NO_COLOR", raising=False)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setattr(cli.shutil, "which", lambda _: pytest.fail("List replies use Rich"))
    cli.display_response("Plain paragraph.\n\n1. Alpha bravo charlie delta echo.\n2. Next.\n\n- Bullet.")
    rendered = output.getvalue()
    assert bool(re.search(r"\x1b\[[0-9;]*36m[^\n]*1", rendered)) == (not no_color)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", rendered)
    first = next(line for line in plain.splitlines() if "Alpha" in line)
    continuation = next(line for line in plain.splitlines() if "charlie" in line)
    assert first.index("Alpha") == continuation.index("charlie")
    assert "• Bullet." in plain


def test_terminal_timestamp_wraps_as_one_unit():
    from rich.console import Console
    from rich.markdown import Markdown

    from karen.model.response import terminal_markdown

    text = "结论：是。截至基准时点2026-11-13 10:09（Asia/Shanghai），"
    output = io.StringIO()
    Console(file=output, width=27).print(Markdown(terminal_markdown(text)))
    assert any("2026-11-13T10:09" in line for line in output.getvalue().splitlines())
    code = "`2026-11-13 10:09`\n\n```text\n2026-11-13 10:09\n```"
    assert terminal_markdown(code) == code


@pytest.mark.parametrize("width,no_color,expect_panel", [(64, False, False), (32, False, False), (64, True, False)])
def test_rich_reply_distinguishes_conclusion_evidence_and_caution(width, no_color, expect_panel):
    from rich.console import Console

    from karen.task.terminal_rendering import TERMINAL_THEME, ReplyMarkdown

    output = io.StringIO()
    console = Console(
        file=output, width=width, theme=TERMINAL_THEME, force_terminal=True,
        color_system="standard", no_color=no_color, _environ={},
    )
    console.print(ReplyMarkdown(
        "结论：价格接近低点。\n\n依据：\n\n1. **价格**低于前收。\n\n"
        "## 风险\n\n数据限制：样本有限。"
    ))
    rendered = output.getvalue()
    assert ("╭" in rendered) == expect_panel
    assert ("\x1b[1;33m" in rendered) == (not no_color)
    assert ("\x1b[1;36m" in rendered) == (not no_color)
    assert all(text in rendered for text in ("价格接近低点", "依据", "风险", "样本有限"))
    output.seek(0)
    output.truncate()
    console.print(ReplyMarkdown("结论：简短回复。"))
    assert "╭" not in output.getvalue()


def test_terminal_progress_replaces_one_line_and_clears_completed_tasks(capsys):
    from karen.observability import Observer

    observer = Observer()
    progress = cli.TerminalProgress()
    progress.accept("task-a")
    assert progress.status_line() == "[task-a] 已接收，正在排队或处理。"
    with observer.listen_stages(progress.update):
        with observer.span("task.turn", task_id="task-a"):
            assert "理解请求" in progress.status_line()
            with observer.span("memory.recall"):
                assert progress.status_line().endswith("查找相关记忆")
            with observer.span("model.call", model_role="private"):
                pass
            with observer.span("memory.recall", trace_id="a" * 32):
                pass
            assert progress.status_line().endswith("查找相关记忆")
        with observer.span("execution", task_id="task-b"):
            assert progress.status_line() == "[task-b · 处理中] 规划并执行 · 另有 1 项任务运行中"
        progress.finish("task-b")
        assert progress.status_line() == "[task-a · 处理中] 查找相关记忆"
        progress.finish("task-a")
    assert progress.status_line() == ""
    assert capsys.readouterr().out == ""


async def test_cli_reopens_task_history_and_accepts_reply_with_original_id(monkeypatch, capsys):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(cli, "deepseek_client", lambda **kwargs: FakeModelClient())
    calls = []

    class Agent(DisplayAgent):
        async def advance(self, session, text, **kwargs):
            calls.append((session, text))
            return TaskTurn(session.model_copy(update={"reply": "交付 " + text}))

    monkeypatch.setattr(cli, "Karen", lambda **kwargs: Agent())

    def set_inputs(*commands):
        inputs = iter(commands)

        async def read():
            try:
                return next(inputs)
            except StopIteration:
                raise EOFError from None

        monkeypatch.setattr(cli, "read_input", read)

    set_inputs("/new 初始请求")
    assert await cli.converse(json_output=True, timezone="Asia/Shanghai") == 0
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    task_id = next(event["task_id"] for event in output if event["type"] == "task")

    set_inputs("/tasks", f"/task {task_id}", f"/reply {task_id} 补充要求")
    assert await cli.converse(json_output=True, timezone="UTC") == 0
    output = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    recent = next(event for event in output if event["type"] == "task")
    assert recent["task_id"] == task_id and recent["answer"] == "交付 补充要求"
    assert any("交付 初始请求" in event.get("message", "") for event in output)
    assert [text for _, text in calls] == ["初始请求", "补充要求"]
    assert calls[1][0].timezone == "Asia/Shanghai"


@pytest.mark.parametrize('no_color', [False, True])
def test_background_reply_keeps_partially_edited_input_and_toolbar(tmp_path, no_color):
    script = tmp_path / 'background_reply.py'
    script.write_text('''
import asyncio, json
from prompt_toolkit.patch_stdout import patch_stdout
from karen import cli

async def main():
    progress = cli.TerminalProgress()
    progress.focus, progress.title = 'first', '中文任务'
    progress.accept('first')
    async def deliver():
        await asyncio.sleep(0.6)
        progress.update('execution', 'second')
        print('BACKGROUND_REPLY', flush=True)
        progress.finish('second')
    with patch_stdout(raw=True):
        background = asyncio.create_task(deliver())
        text = await cli.read_input(progress=progress)
        await background
    print('RESULT=' + json.dumps(text), flush=True)
asyncio.run(main())
''')
    env = {'NO_COLOR': '1'} if no_color else {}
    with terminal_command([sys.executable, '-u', str(script)], extra_env=env) as (_, master, read_until, wait_for_exit):
        read_until('❯'.encode())
        os.write(master, '已输入错'.encode())
        received = read_until(b'BACKGROUND_REPLY')
        os.write(master, b'\x7f' + '的文字'.encode() + b'\r')
        received += read_until(b'RESULT=')
        received += read_until(b'\n')
        assert json.dumps('已输入的文字').encode() in received
        assert wait_for_exit() == 0


def test_rerank_cli_parameters_forwarded_and_validate_budget(monkeypatch, capsys):
    received = []

    async def run(**kwargs):
        received.append(kwargs)
        return 0

    monkeypatch.setattr(cli, "converse", run)
    monkeypatch.setattr(sys, "argv", ["karen", "--rerank-thinking", "on", "--rerank-input-kib", "96"])
    with pytest.raises(SystemExit) as outcome:
        cli.main()
    assert outcome.value.code == 0
    assert received[0]["rerank_thinking"] == "on" and received[0]["rerank_input_kib"] == 96
    monkeypatch.setattr(sys, "argv", ["karen", "--rerank-input-kib", "0"])
    with pytest.raises(SystemExit) as outcome:
        cli.main()
    assert outcome.value.code == 2
    assert "--rerank-input-kib" in capsys.readouterr().err


def test_memory_budget_defaults_to_128_kib_with_cli_precedence(monkeypatch):
    from karen.context.budgets import MemoryBudgets

    monkeypatch.delenv("KAREN_MEMORY_RERANK_INPUT_BYTES", raising=False)
    assert MemoryBudgets.from_env().rerank_input_bytes == 128 * 1024
    monkeypatch.setenv("KAREN_MEMORY_RERANK_INPUT_BYTES", str(48 * 1024))
    assert MemoryBudgets.from_env().rerank_input_bytes == 48 * 1024
    budgets = MemoryBudgets.from_env(rerank_input_bytes=96 * 1024)
    assert budgets.rerank_input_bytes == 96 * 1024
    assert budgets.context_bytes == MemoryBudgets().context_bytes


@pytest.mark.parametrize("configured,expected", [(None, True), ("on", True), ("off", False)])
def test_dependency_ready_scheduling_defaults_on_and_can_be_disabled(monkeypatch, configured, expected):
    name = "KAREN_DEPENDENCY_READY_SCHEDULING"
    if configured is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, configured)
    config = cli.create_execution_config(cli.Observer(), 4096)
    if not hasattr(config, "dependency_ready_scheduling"):
        pytest.skip("Installed graph engine does not provide dependency-ready scheduling")
    assert config.dependency_ready_scheduling == expected
