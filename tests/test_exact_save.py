"""The exact-save shortcut never reconstructs prior answers with a model."""
from pathlib import Path

import pytest
from dynamic_graph import DynamicGraphEngine, EngineConfig, FakeModelClient, ModelBindings
from dynamic_graph.tools import file_write_text_tool

from karen import IntentRecognizer, IntentSession, Karen
from karen.task import TaskInteraction, TaskManager
from karen.task.resources import ExecutionResources
from karen.task.storage import TaskStore

BODY = '## 原文\n\n  中文和 emoji 🪨\r\n保留中间两个空格  和空行'
QUESTION = "两种岩石有什么区别？"


def knowledge_routing():
    return {
        "input_types": ["question"], "handling": "respond",
        "task_relation": "new", "conversation_answer": True, "reason": "普通知识问题",
    }


def setup(tmp_path, verifier=None, *, protect_write=False):
    model = FakeModelClient([
        knowledge_routing(), {"decision": {"outcome": "reply", "answer": BODY}},
    ])
    engine = DynamicGraphEngine(
        config=EngineConfig(runs_dir=tmp_path.resolve() / "runs"),
        models=ModelBindings(planner=model, worker=model),
    )
    guard = ExecutionResources()
    engine.register_tool(guard.file_tool(
        file_write_text_tool(root=tmp_path), root=tmp_path, write=True, external_effects=protect_write,
    ))
    if verifier is not None:
        engine.register_tool(guard.file_tool(verifier(root=tmp_path), root=tmp_path))
    store = TaskStore(tmp_path / "tasks")
    agent = Karen(
        intent=IntentRecognizer(model), engine=engine, resources=guard,
        snapshot_deliveries=store.snapshot, link_run=store.link_run, approved_call=store.approved_call,
    )
    manager = TaskManager(agent, store=store)
    return model, manager, store, TaskInteraction(manager, IntentSession())


@pytest.fixture
def save_directory():
    import tempfile
    with tempfile.TemporaryDirectory(prefix="karen-exact-test-", dir="/tmp") as temporary:
        yield Path(temporary)


@pytest.mark.parametrize("named", [False, True])
async def test_exact_reply_file_with_no_further_model_calls(save_directory, named):
    from karen.task.exact_save import verify_exact_text_tool
    model, manager, store, interaction = setup(save_directory, verify_exact_text_tool)
    target = save_directory / "答复.md"
    try:
        assert await interaction.accept_input(QUESTION) == BODY
        before = len(model.requests)
        request = f'将之前“{QUESTION.rstrip("？")}”的回答保存到{target}' if named else f"把刚才的回答原样保存到 {target}"
        await interaction.accept_input(request)
        await manager.drain()
        assert target.exists(), [(t.state,t.error,t.turn.result.diagnostics if t.turn and t.turn.result else None) for t in manager.tasks.values()]
        assert target.read_bytes() == BODY.encode()
        assert len(model.requests) == before == 2
        task, = manager.tasks.values()
        assert task.state == "completed"
        assert task.turn.result.outputs["files"] == [str(target.resolve())]
        item, = task.turn.deliverables
        assert item["kind"] == "file" and item["available"] is True
        assert item["source_path"] == str(target.resolve())
        assert (store.files / item["relative_path"]).read_bytes() == BODY.encode()
        assert "file.verify_text_sha256@1.0.0" not in manager.agent._execution_policy().allowed_tools
    finally:
        await manager.close()
        store.close()


def test_quoted_topic_chooses_only_an_exact_unique_source_and_new_file(save_directory):
    from uuid import uuid4

    from karen.task.exact_save import exact_save

    topic = "仰韶分期测试_" + uuid4().hex
    request = f'将之前“{topic}”的回答保存到/tmp'
    candidate = exact_save(request, prior=[(topic + "？", BODY), ("无关旧问题", "其他答案")])
    assert candidate is not None
    assert candidate.body == BODY and candidate.path == str((Path("/tmp") / f"{topic}.md").resolve())
    assert exact_save(request, prior=[(topic, BODY), (topic, "另一个答案")]) is None
    assert exact_save(request, prior=[(topic + "的区别", BODY)]) is None

    target = save_directory / "已有文件.md"
    target.write_text("不可覆盖")
    assert exact_save(f"把刚才的回答原样保存到 {target}", latest=BODY) is None
    assert target.read_text() == "不可覆盖"
    assert exact_save(f"把刚才的回答原样保存到 {save_directory}/x.md && touch /tmp/x", latest=BODY) is None
    assert exact_save("把刚才的回答原样保存到 /etc/x.md", latest=BODY) is None
    assert exact_save(f"把之前的回答原样保存到 {save_directory}/x.md", latest=BODY) is None


async def test_exact_save_protected_graph_accepts_only_durable_approval(save_directory):
    from karen.task.exact_save import verify_exact_text_tool

    model, manager, store, interaction = setup(save_directory, verify_exact_text_tool, protect_write=True)
    target = save_directory / "受保护的答复.md"
    try:
        assert await interaction.accept_input(QUESTION) == BODY
        await interaction.accept_input(f"把刚才的回答原样保存到 {target}")
        await manager.drain()
        assert not target.exists()
        task, = manager.tasks.values()
        event = task.turns[-1].event
        assert task.state == "waiting_approval"
        assert event.approval["tool"] == "file.write_text@1.0.0"
        assert BODY not in str(event.approval["summary"])
        run_id = task.turn.result.run_id
        assert manager.decide_approval(event.approval["approval_id"], approved=True)
        await manager.drain()
        assert task.state == "completed"
        assert task.turn.result.run_id == run_id
        assert target.read_bytes() == BODY.encode()
        assert len(model.requests) == 2
    finally:
        await manager.close()
        store.close()


async def test_save_does_not_claim_source_when_awaiting_clarification(save_directory, monkeypatch):
    from karen.intent.recognizer import ClarificationItem
    from karen.task.exact_save import verify_exact_text_tool

    model, manager, store, interaction = setup(save_directory, verify_exact_text_tool)
    target = save_directory / "不应生成.md"

    async def ask(session, text, **kwargs):
        from karen import TaskTurn

        return TaskTurn(session.model_copy(update={"clarification_items": (
            ClarificationItem(question_id="scope", text="哪一期？", asked_after=0),
        )}))

    try:
        assert await interaction.accept_input(QUESTION) == BODY
        monkeypatch.setattr(manager.agent, "advance", ask)
        await interaction.accept_input("/new 另一个请求")
        await manager.drain()
        await interaction.accept_input(f"把刚才的回答原样保存到 {target}")
        await manager.drain()
        assert not target.exists()
        task, = manager.tasks.values()
        assert task.state == "waiting"
    finally:
        await manager.close()
        store.close()
