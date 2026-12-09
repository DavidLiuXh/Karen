"""Offline P0 acceptance through the real CLI, SQLite and Weixin outbox."""
import asyncio
from datetime import UTC, datetime

import pytest
from dynamic_graph import RunResult
from test_weixin_channel import Client, incoming

from karen import IntentSession, TaskTurn
from karen.channels.weixin import WeixinChannel, WeixinError, WeixinStore
from karen.channels.weixin.api import API_URL
from karen.channels.weixin.auth import Credentials
from karen.intent.recognizer import ClarificationItem, Message
from karen.observability import Observer
from karen.task import TaskManager
from karen.task.console import run_console
from karen.task.storage import TaskStore

REQUEST = "调研 3FS 元数据架构，给我带出处的报告"
QUESTION = "重点看元数据组织还是性能基准？"
REPLY = "聚焦元数据组织，不需要性能数字"
REPORT = "3FS 元数据组织报告：目录项以父目录 inode 为索引的一部分。"
SOURCE = "https://github.com/deepseek-ai/3FS/blob/main/docs/design_notes.md"


class ResearchAgent:
    """Script the semantics while keeping routing, lifecycle and delivery real."""

    def __init__(self):
        self.calls = []
        self.delivered = []

    async def advance(self, session, text, *, received_at, task_id, continue_task, **kwargs):
        self.calls.append((session, text, task_id, continue_task))
        history = (*session.messages, Message(role="user", content=text))
        if text == REQUEST:
            item = ClarificationItem(question_id="focus", text=QUESTION, asked_after=1)
            return TaskTurn(session.model_copy(update={
                "messages": history,
                "clarification_items": (item,),
                "reference_time_utc": received_at,
            }))
        return TaskTurn(
            session.model_copy(update={"messages": history, "clarification_items": ()}),
            RunResult(
                run_id="offline-report", execution_status="COMPLETED", output_complete=True,
                outputs={"answer": REPORT, "evidence": [{"source": SOURCE, "text": "3FS 设计说明"}]},
            ),
        )

    def record_response(self, session, text, **kwargs):
        self.delivered.append((session, text))
        return ()


class ReportClient(Client):
    def __init__(self, fail_report):
        super().__init__()
        self.fail_report = fail_report
        self.report_failures = 0

    async def send(self, peer, item, **kwargs):
        if self.fail_report and REPORT in item.get("text_item", {}).get("text", ""):
            self.fail_report = False
            self.report_failures += 1
            self.send_attempts.append((peer, item, kwargs))
            raise WeixinError("WEIXIN_NETWORK_FAILED", retryable=True)
        return await super().send(peer, item, **kwargs)


async def wait_for(predicate, channel_task):
    async with asyncio.timeout(8):
        while not predicate():
            if channel_task.done():
                await channel_task
                pytest.fail("Weixin channel stopped before delivering the expected result")
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("delivery", ["first-send", "retry", "crash-before-outbox"])
async def test_p0_cli_restart_weixin_clarification_and_sourced_report(tmp_path, delivery):
    fail_report = delivery == "retry"
    crash = delivery == "crash-before-outbox"
    task_root = tmp_path / "tasks"
    template = IntentSession(timezone="Asia/Shanghai")
    original_agent = ResearchAgent()
    first_store = TaskStore(task_root)
    first_manager = TaskManager(original_agent, store=first_store)
    console_output = []
    console_inputs = iter([REQUEST])

    async def read_input():
        message = next(console_inputs, None)
        if message is None:
            raise EOFError
        return message

    try:
        assert await run_console(
            first_manager, template, read_input=read_input, display=console_output.append,
        ) == 0
        assert len(first_manager.tasks) == 1
        task_id = next(iter(first_manager.tasks))
        assert first_manager.tasks[task_id].state == "waiting"
        assert any(task_id in output and QUESTION in output for output in console_output)
        original_session = first_store.session(task_id)
        assert original_session.reference_time_utc is not None
    finally:
        await first_manager.close()
        first_store.close()

    # Rebuild both the managed task objects and their foreground interpreter state.
    restarted_agent = ResearchAgent()
    second_store = TaskStore(task_root)
    second_manager = TaskManager(restarted_agent, store=second_store)
    credentials = Credentials("fake-token", "offline-bot", "owner", API_URL)
    transport = ReportClient(fail_report)
    weixin_store = WeixinStore(tmp_path / "weixin", credentials)
    channel_task = console_task = None
    try:
        assert second_manager.tasks[task_id].session is None
        assert second_manager.tasks[task_id].state == "waiting"
        channel = WeixinChannel(
            agent=restarted_agent, client=transport, store=weixin_store, credentials=credentials,
            initial_session=template, observer=Observer(), manager=second_manager,
        )

        resumed_console_output = []
        console_listening = asyncio.Event()

        async def listen_console():
            console_listening.set()
            await asyncio.Future()

        console_task = asyncio.create_task(run_console(
            second_manager, template, read_input=listen_console, display=resumed_console_output.append,
        ))
        await asyncio.wait_for(console_listening.wait(), timeout=3)

        crash_message = "inject crash after task settlement and before outbox persistence"
        if crash:
            finish = weixin_store.finish

            def crash_on_result(row, session, text, **kwargs):
                if REPORT in text:
                    raise RuntimeError(crash_message)
                return finish(row, session, text, **kwargs)

            weixin_store.finish = crash_on_result

        owner = incoming(f"/reply {task_id} {REPLY}", identifier=2,
                         create_time_ms=int(datetime(2026, 12, 9, 6, tzinfo=UTC).timestamp() * 1000))
        outsider = incoming(f"/reply {task_id} 别人的话", identifier=3, owner="stranger")
        await transport.batches.put({"msgs": [outsider, owner, owner], "get_updates_buf": "after-reply"})
        channel_task = asyncio.create_task(channel.run())

        if fail_report:
            # Observe the durable pending outbox entry before making it eligible for retry.
            await wait_for(lambda: transport.report_failures == 1, channel_task)
            pending = weixin_store.db.execute(
                "SELECT client_id, status, attempts FROM outbox WHERE attempts = 1"
            ).fetchone()
            assert pending is not None and pending["status"] == "pending"
            with weixin_store.db:
                weixin_store.db.execute(
                    "UPDATE outbox SET next_attempt = 0 WHERE client_id = ?",
                    (pending["client_id"],),
                )

        if crash:
            with pytest.raises(RuntimeError, match=crash_message):
                await asyncio.wait_for(channel_task, timeout=8)
            assert list(second_store.history(task_id))[-1]["state"] == "completed"
            assert weixin_store.db.execute(
                "SELECT status FROM inbox WHERE message_id = '2'"
            ).fetchone()["status"] == "running"
            assert not any(REPORT in str(item) for _, item, _ in transport.sent)

            console_task.cancel()
            await asyncio.gather(console_task, return_exceptions=True)
            console_task = None
            await second_manager.close()
            second_store.close()
            weixin_store.close()
            second_store = TaskStore(task_root)
            recovery_agent = ResearchAgent()
            second_manager = TaskManager(recovery_agent, store=second_store)
            weixin_store = WeixinStore(tmp_path / "weixin", credentials)
            transport = ReportClient(False)
            channel = WeixinChannel(
                agent=recovery_agent, client=transport, store=weixin_store, credentials=credentials,
                initial_session=template, observer=Observer(), manager=second_manager,
            )
            channel_task = asyncio.create_task(channel.run())
        else:
            recovery_agent = restarted_agent

        await wait_for(lambda: any(SOURCE in body for _, body in recovery_agent.delivered), channel_task)
        if crash:
            assert recovery_agent.calls == []
        assert not any(REPORT in output for output in resumed_console_output)
        report_items = [
            (peer, item["text_item"]["text"], metadata)
            for peer, item, metadata in transport.sent
            if REPORT in item.get("text_item", {}).get("text", "")
        ]
        assert len(report_items) == 1
        peer, report_text, sent_metadata = report_items[0]
        assert peer == "owner"
        assert sent_metadata["context_token"] == "context-2"
        assert task_id in report_text and SOURCE in report_text
        if fail_report:
            assert sent_metadata["client_id"] == pending["client_id"]
        assert weixin_store.cursor == "after-reply"
        assert [row["message_id"] for row in weixin_store.db.execute(
            "SELECT message_id FROM inbox ORDER BY id"
        )] == ["2"]
        assert len(restarted_agent.calls) == 1
        session, text, resumed_id, continued = restarted_agent.calls[0]
        assert resumed_id == task_id and continued and text == REPLY
        assert session.request_id == original_session.request_id
        assert session.reference_time_utc == original_session.reference_time_utc
        assert session.questions == (QUESTION,)
        assert [m.content for m in session.messages if m.role == "user"] == [REQUEST]
        assert list(second_manager.tasks) == [task_id]
        assert second_manager.tasks[task_id].state == "completed"
        history = second_store.history(task_id)
        assert [(row["text"], row["state"]) for row in history] == [(REQUEST, "waiting"), (REPLY, "completed")]
        assert SOURCE in second_manager.history(task_id)
    finally:
        running = [handle for handle in (console_task, channel_task) if handle is not None]
        for handle in running:
            handle.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        await second_manager.close()
        weixin_store.close()
        second_store.close()


@pytest.mark.parametrize(
    ("wrong_account", "wrong_owner"),
    [("other-bot", "owner"), ("offline-bot", "other-owner")],
)
async def test_p0_restart_only_exposes_shared_history_to_bound_weixin_identity(
    tmp_path, wrong_account, wrong_owner,
):
    from karen.task.storage import TaskStorageError

    task_root = tmp_path / "tasks"
    weixin_root = tmp_path / "weixin"
    observer = Observer()
    template = IntentSession()
    trusted = Credentials("token-1", "offline-bot", "owner", API_URL)
    wrong_binding = Credentials("token-2", wrong_account, wrong_owner, API_URL)
    renewed = Credentials("token-3", "offline-bot", "owner", API_URL)

    async def attach(credentials, *, rejects=False):
        store = TaskStore(task_root)
        agent = ResearchAgent()
        manager = TaskManager(agent, store=store)
        # Use fresh channel state to prove the task ledger also enforces the binding
        # even if the earlier WeixinStore is unavailable after rebinding.
        weixin_store = WeixinStore(weixin_root / credentials.token, credentials)

        def channel():
            return WeixinChannel(
                agent=agent, client=ReportClient(False), store=weixin_store, credentials=credentials,
                initial_session=template, observer=observer, manager=manager,
            )

        try:
            if rejects:
                with pytest.raises(TaskStorageError, match="TASK_WEIXIN_OWNER_MISMATCH"):
                    channel()
            else:
                assert channel().manager is manager
        finally:
            await manager.close()
            weixin_store.close()
            store.close()

    await attach(trusted)
    await attach(wrong_binding, rejects=True)
    # Token rotation for the same account/owner pair is not a change of audience.
    await attach(renewed)


@pytest.mark.parametrize("execution_status", ["COMPLETED", "FAILED"])
async def test_p0_resend_cli_snapshot_as_weixin_attachment_without_running_task(tmp_path, execution_status):
    import json
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from karen.channels.weixin.media import decrypt

    original_bytes = (REPORT + "\n" + SOURCE + "\n").encode()
    task_root = tmp_path / "tasks"
    records = tmp_path / "run" / "artifacts"
    records.mkdir(parents=True)
    template = IntentSession()

    class AttachmentClient(Client):
        def __init__(self):
            super().__init__()
            self.uploads = []

        async def request(self, method, *, body):
            assert method == "ilink/bot/getuploadurl"
            assert body["to_user_id"] == "owner"
            assert body["rawsize"] == len(original_bytes)
            return {"upload_param": "fake-upload"}

        async def transfer(self, method, url, *, content, **kwargs):
            assert method == "POST"
            self.uploads.append(content)
            return b"", {"x-encrypted-param": "fake-download"}

    with TemporaryDirectory(dir="/tmp") as directory:
        original = Path(directory).resolve() / "report.md"
        original.write_bytes(original_bytes)
        receipt = records / "write-1.json"
        receipt.write_text(json.dumps({
            "source_node": "write",
            "capability": "file.write_text@1.0.0",
            "output": {"path": str(original), "bytes_written": len(original_bytes)},
        }))
        result = RunResult(
            run_id="accepted-cli-report",
            execution_status=execution_status,
            output_complete=execution_status == "COMPLETED",
            outputs={"answer": REPORT, "files": [str(original)]},
            artifacts=[{"path": str(receipt), "node_id": "write", "commit_state": "committed"}],
            recording={"status": "complete", "path": str(records.parent)},
        )
        cli_store = TaskStore(task_root)

        class FileAgent(ResearchAgent):
            async def advance(self, session, text, *, task_id, turn_id, **kwargs):
                snapshots = cli_store.snapshot(task_id, turn_id, result)
                assert snapshots[0]["available"]
                return TaskTurn(session, result, deliverables=snapshots)

        cli_manager = TaskManager(FileAgent(), store=cli_store)
        cli_inputs = iter([REQUEST])

        async def read():
            line = next(cli_inputs, None)
            if line is None:
                raise EOFError
            return line

        try:
            assert await run_console(cli_manager, template, read_input=read, display=lambda _: None) == (
                0 if execution_status == "COMPLETED" else 1
            )
            task_id = next(iter(cli_manager.tasks))
        finally:
            await cli_manager.close()
            cli_store.close()

        # A resend may never reread the mutable path from the old run.
        original.write_text("This later edit must not be sent.")

    second_store = TaskStore(task_root)
    agent = ResearchAgent()
    manager = TaskManager(agent, store=second_store)
    credentials = Credentials("fake-token", "offline-bot", "owner", API_URL)
    transport = AttachmentClient()
    weixin_store = WeixinStore(tmp_path / "weixin", credentials)
    channel_task = None
    try:
        channel = WeixinChannel(
            agent=agent, client=transport, store=weixin_store, credentials=credentials,
            initial_session=template, observer=Observer(), manager=manager,
        )
        good = incoming(f"/files {task_id}", identifier=7)
        bad = incoming(f"/files {task_id}", identifier=8, owner="stranger")
        await transport.batches.put({"msgs": [bad, good, good]})
        channel_task = asyncio.create_task(channel.run())
        await wait_for(lambda: any(item.get("type") == 4 for _, item, _ in transport.sent), channel_task)
        peer, item, metadata = next(delivery for delivery in transport.sent if delivery[1].get("type") == 4)
        assert peer == "owner" and metadata["context_token"] == "context-7"
        assert item["file_item"]["file_name"] == "report.md"
        assert len(transport.uploads) == 1
        content = decrypt(transport.uploads[0], item["file_item"]["media"]["aes_key"])
        assert content == original_bytes
        assert agent.calls == []
        assert [(row["text"], row["state"]) for row in second_store.history(task_id)] == [
            (REQUEST, execution_status.lower()),
        ]
    finally:
        if channel_task is not None:
            channel_task.cancel()
            await asyncio.gather(channel_task, return_exceptions=True)
        await manager.close()
        weixin_store.close()
        second_store.close()
