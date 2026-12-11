"""Ordinary questions use a conversation, not the durable task queue."""
from types import SimpleNamespace

from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession, Karen
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore

FIRST = "新石器时代与旧石器时代的区别是什么？"
SECOND = "新石器时代最有代表性的遗址是什么？"


def route(relation="new", *, chat=True):
    return {"input_types": ["question"] if chat else ["task_request"],
            "handling": "respond" if chat else "assess", "task_relation": relation,
            "reason": "知识问答" if chat else "需要完成交付物",
            "conversation_answer": chat}


def reply(text):
    return {"decision": {"outcome": "reply", "answer": text}}


async def test_two_related_questions_do_not_admit_tasks(tmp_path):
    model = FakeModelClient([
        route(), reply("旧石器时代主要使用打制石器，新石器时代出现磨制石器和农业。"),
        route("continue"), reply("如果以中国为例，可以介绍半坡遗址。"),
    ])
    store = TaskStore(tmp_path)
    manager = TaskManager(Karen(intent=IntentRecognizer(model), engine=SimpleNamespace()), store=store)
    interaction = TaskInteraction(manager, IntentSession())
    try:
        assert "打制石器" in await interaction.accept_input(FIRST)
        assert "半坡" in await interaction.accept_input(SECOND)
        assert not manager.tasks
        assert not manager.restore_interrupted()
        assert interaction.submitted_task_id is None
        assert interaction.pending is None
    finally:
        await manager.close()
        store.close()


async def test_combined_questions_do_not_admit_task(tmp_path):
    model = FakeModelClient([route(), reply("一、石器和生计不同。二、半坡是中国的代表性遗址之一。")])
    store = TaskStore(tmp_path)
    manager = TaskManager(Karen(intent=IntentRecognizer(model), engine=SimpleNamespace()), store=store)
    try:
        interaction = TaskInteraction(manager, IntentSession())
        answer = await interaction.accept_input(FIRST + "\n" + SECOND)
        assert "生计" in answer and "半坡" in answer
        assert not manager.tasks
    finally:
        await manager.close()
        store.close()


async def test_real_request_still_enters_queue_with_chat_context(tmp_path, monkeypatch):
    import asyncio

    model = FakeModelClient([route(), reply("前者以农业和定居为代表。"), route("continue", chat=False)])
    store = TaskStore(tmp_path)
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    manager = TaskManager(agent, store=store)
    interaction = TaskInteraction(manager, IntentSession())
    received = asyncio.Event()

    try:
        await interaction.accept_input(FIRST)

        async def advance(session, text, **kwargs):
            assert any(m.content == FIRST for m in session.messages)
            assert kwargs["task_id"] and kwargs["routing"].handling == "assess"
            received.set()
            return SimpleNamespace(result=None, response="报告已完成", session=session,
                                   trace_id=None, deliverables=())

        monkeypatch.setattr(agent, "advance", advance)
        await interaction.accept_input("请把刚才的内容整理成一份 Markdown 报告，保存到文件。")
        await asyncio.wait_for(received.wait(), timeout=2)
        assert len(manager.tasks) == 1
    finally:
        await manager.close()
        store.close()


async def test_cli_question_answers_do_not_show_task_metadata(tmp_path):
    import json

    from karen.task.console import run_console

    model = FakeModelClient([route(), reply("打制与磨制。"), route("continue"), reply("以半坡为例。")])
    store = TaskStore(tmp_path)
    manager = TaskManager(Karen(intent=IntentRecognizer(model), engine=SimpleNamespace()), store=store)
    inputs = iter((FIRST, SECOND))
    outputs = []

    async def read_input():
        text = next(inputs, None)
        if text is None:
            raise EOFError
        return text

    def display(text, **_):
        outputs.append(json.loads(text))

    try:
        assert await run_console(
            manager, IntentSession(), read_input=read_input, display=display, json_output=True,
        ) == 0
        assert [entry for entry in outputs if entry["type"] != "notice"] == [
            {"type": "reply", "answer": "打制与磨制。"},
            {"type": "reply", "answer": "以半坡为例。"},
        ]
        assert not manager.tasks
    finally:
        await manager.close()
        store.close()


async def test_weixin_question_answers_use_outbox_without_tasks(tmp_path):
    import asyncio

    from test_p0_cross_channel import wait_for
    from test_weixin_channel import Client, incoming

    from karen.channels.weixin import WeixinChannel, WeixinStore
    from karen.channels.weixin.api import API_URL
    from karen.channels.weixin.auth import Credentials
    from karen.observability import Observer

    model = FakeModelClient([route(), reply("打制与磨制。"), route("continue"), reply("以半坡为例。")])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    credentials = Credentials("offline-token", "offline-bot", "owner", API_URL)
    store = WeixinStore(tmp_path / "weixin", credentials)
    client = Client()
    channel = WeixinChannel(
        agent=agent, client=client, store=store, credentials=credentials,
        initial_session=IntentSession(), observer=Observer(),
    )
    runner = asyncio.create_task(channel.run())
    try:
        await client.batches.put({"msgs": [incoming(FIRST), incoming(SECOND, identifier=2)],
                                  "get_updates_buf": "offline"})
        await wait_for(lambda: len(client.sent) == 2, runner)
        assert [item["text_item"]["text"] for _, item, _ in client.sent] == [
            "打制与磨制。", "以半坡为例。",
        ]
        assert not channel.manager.tasks
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)
        store.close()


async def test_failed_answer_does_not_admit_task_or_drop_chat_context(tmp_path, monkeypatch):
    from karen.message import messages

    model = FakeModelClient([route(), reply("打制与磨制。"), route("continue")])
    store = TaskStore(tmp_path)
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    manager = TaskManager(agent, store=store)
    try:
        interaction = TaskInteraction(manager, IntentSession())
        await interaction.accept_input(FIRST)
        previous = interaction.conversation

        async def fail(*_, **__):
            raise TimeoutError

        monkeypatch.setattr(agent, "answer_conversation", fail)
        assert await interaction.accept_input(SECOND) == messages.CONVERSATION_ANSWER_FAILED
        assert not manager.tasks
        assert interaction.conversation == previous
    finally:
        await manager.close()
        store.close()


async def test_interactive_conversation_reply_formats_markdown_at_normal_contrast(monkeypatch):
    import io
    import sys
    from functools import partial

    from rich.text import Text

    from karen import cli
    from karen.task.console import run_console

    class Terminal(io.StringIO):
        def isatty(self):
            return True

    answer = "## 新旧石器时代\n\n**主要区别**：生产与生活方式。\n\n- 打制石器\n- 磨制石器"
    model = FakeModelClient([route(), reply(answer)])
    manager = TaskManager(Karen(intent=IntentRecognizer(model), engine=SimpleNamespace()))
    inputs = iter((FIRST, "/help"))
    terminal = Terminal()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(sys, "stdout", terminal)

    async def read_input():
        text = next(inputs, None)
        if text is None:
            raise EOFError
        return text

    assert await run_console(
        manager, IntentSession(), read_input=read_input,
        display=partial(cli.display_response, notice=True), display_reply=cli.display_response,
    ) == 0
    rendered = Text.from_ansi(terminal.getvalue())
    assert "## 新旧石器时代" not in rendered.plain
    assert "**主要区别**" not in rendered.plain
    assert "新旧石器时代" in rendered.plain and "磨制石器" in rendered.plain
    assert "任务 ID" not in rendered.plain
    assert "/help" in rendered.plain or "/tasks" in rendered.plain
    for label in ("主要区别", "生产与生活方式", "打制石器"):
        start = rendered.plain.index(label)
        assert not any(span.start <= start < span.end and
                       (span.style == "dim" or getattr(span.style, "dim", None) is True)
                       for span in rendered.spans)
