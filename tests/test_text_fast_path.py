"""First-wave replay: the same first answer and rewrite through the CLI."""
from types import SimpleNamespace

import pytest
from dynamic_graph import DynamicGraphEngine, EngineConfig, FakeModelClient, ModelBindings
from dynamic_graph.models.client import ModelResponse
from intent_helpers import ClarityAwareModel
from test_execution import graph_response, ready

from karen import IntentRecognizer, IntentSession, Karen
from karen.task import TaskManager
from karen.task.console import run_console

FIRST = "新石器时代与旧石器时代的区别是什么？"
SECOND = "新石器时代最有代表性的遗址是什么？"
EDIT = "把刚才的回答压缩成一句话，在聊天里给我。"
BODY = "在中国可以举半坡遗址为例，它是仰韶文化的典型聚落。"
REWRITE = "半坡遗址是中国新石器时代仰韶文化的典型聚落。"


class ReplayModel(ClarityAwareModel):
    async def generate(self, request):
        if request.role == "intent_router":
            self.requests.append(request)
            data = request.input_data
            editing = data["text"] == EDIT
            payload = {
                "input_types": ["task_request" if editing else "question"],
                "handling": "assess" if editing else "respond",
                "task_relation": "new" if data["text"] == FIRST else "continue",
                "conversation_answer": not editing,
                "reason": "frozen route",
            }
            if "conversation_rewrite" in request.output_schema["properties"]:
                payload["conversation_rewrite"] = editing
            return ModelResponse(payload)
        if request.role == "intent_response":
            self.requests.append(request)
            text = request.input_data["messages"][-1]["content"]
            if text != FIRST:
                assert FIRST in str(request.input_data["messages"])
            if text == EDIT:
                assert BODY in str(request.input_data["messages"])
            return ModelResponse({"decision": {"outcome": "reply", "answer": {
                FIRST: "前者以磨制石器和定居农业为典型特征，后者以打制石器为主。",
                SECOND: BODY, EDIT: REWRITE,
            }[text]}})
        if request.role == "intent":
            self.requests.append(request)
            assert BODY in str(request.input_data["messages"])
            draft = ready()
            draft["decision"]["goal"].update(objective=EDIT, success_criteria=["保留半坡与仰韶关系"])
            return ModelResponse(draft)
        return await super().generate(request)


def build_replay(root, mode):
    model = ReplayModel([])
    planner, worker = FakeModelClient([graph_response()]), FakeModelClient([{"draft": REWRITE}])
    engine = DynamicGraphEngine(config=EngineConfig(runs_dir=root),
                                models=ModelBindings(planner, worker))
    options = {} if mode == "off" else {"text_fast_path": mode}
    return Karen(intent=IntentRecognizer(model, **options), engine=engine), model, planner, worker


async def cli_replay(root, mode):
    agent, model, planner, worker = build_replay(root, mode)
    screen = []
    manager = TaskManager(agent)
    inputs = iter((FIRST, SECOND, EDIT))

    async def read():
        value = next(inputs, None)
        if value is None:
            raise EOFError
        return value

    try:
        assert await run_console(manager, IntentSession(), read_input=read, display=screen.append) == 0
        assert any(BODY in line for line in screen)
        assert any(REWRITE in line for line in screen)
        return ([r.role for r in model.requests], len(planner.requests),
                len(worker.requests), len(manager.tasks))
    finally:
        await manager.close()


async def test_baseline_rewrite_uses_general_planner(tmp_path):
    roles, plans, workers, tasks = await cli_replay(tmp_path / "off", "off")
    assert plans == workers == tasks == 1
    assert roles == ["intent_router", "intent_response"] * 2 + [
        "intent_router", "intent_clarity", "intent",
    ]


@pytest.mark.parametrize("mode", ["shadow", "on"])
async def test_cli_replay_modes_preserve_both_answers(tmp_path, mode):
    baseline, _, _, _ = await cli_replay(tmp_path / "off", "off")
    roles, plans, workers, tasks = await cli_replay(tmp_path / mode, mode)
    if mode == "shadow":
        assert plans == workers == tasks == 1
        assert roles == baseline
    else:
        assert plans == workers == tasks == 0
        assert roles == ["intent_router", "intent_response"] * 3


@pytest.mark.parametrize("kind,text", [
    ("mixed", "缩写上一条，再查最新的发掘进度。"),
    ("research", "查实刚才回答的每条结论，附原文。"),
    ("file", "把刚才的答复改为表格并保存为文件。"),
    ("pending", "压缩成 200 字。"),
    ("other_task", "把任务 12345678 的报告缩短。"),
    ("wrong_owner", "帮我改这封和前面无关的信。"),
    ("weixin", "压缩后直接发到我绑定的微信。"),
    ("reminder", "明天提醒我润色它。"),
    ("missing", EDIT),
])
async def test_non_candidates_keep_the_old_path(kind, text):
    from karen.intent.recognizer import ClarificationItem, Message

    updates = {
        "messages": (Message(role="user", content=SECOND), Message(role="assistant", content=BODY)),
    }
    if kind == "pending":
        updates["clarification_items"] = (ClarificationItem(
            question_id="q", asked_after=1, text="需要保留哪部分？",
        ),)
    route = {"input_types": ["task_request"], "handling": "assess",
             "task_relation": "continue", "reason": "frozen"}
    if kind == "mixed":
        # Even erroneous positive opt-in cannot override a mixed route.
        route.update(input_types=["question", "task_request"], conversation_rewrite=True)
    if kind == "wrong_owner":
        route.update(task_relation="new", conversation_rewrite=True)
    if kind == "weixin":
        route.update(weixin_message="原文", conversation_rewrite=True)
    if kind == "reminder":
        route.update(schedule_reminder=True, conversation_rewrite=True)
    if kind in {"file", "research"}:
        route["conversation_rewrite"] = False
    model = FakeModelClient([route])
    routing = await IntentRecognizer(model, text_fast_path="on").classify(
        IntentSession().model_copy(update=updates), text,
        allow_text_rewrite=kind != "other_task",
    )
    assert routing.handling == "assess" and not routing.conversation_answer
    request, = model.requests
    assert ("conversation_rewrite" in request.output_schema["properties"]) == (
        kind not in {"pending", "other_task"}
    )


async def test_missing_link_does_not_turn_approval_into_new_planning(tmp_path):
    from karen.task.storage import TaskStore

    # A damaged or independently migrated task row must fail closed. Do not
    # try to resubmit its original text even if the approval ID matches.
    store = TaskStore(tmp_path / "tasks")
    manager = TaskManager(SimpleNamespace(), store=store)
    try:
        manager.tasks["abcd1234"] = SimpleNamespace(
            task_id="abcd1234", state="waiting_approval", closed=False, save_failed=False, runner=None,
        )
        store.latest_turn = lambda task_id: {
            "approval_json": '{"approval_id": "approve-original"}', "run_id": None,
        }

        def unexpected(*args, **kwargs):
            pytest.fail("missing checkpoint must not reach admission")
        manager.submit = unexpected
        assert not manager.decide_approval("approve-original", approved=True)
    finally:
        manager.tasks.clear()
        await manager.close()
        store.close()


async def test_weixin_keeps_reply_context_and_does_not_plan(tmp_path):
    from test_weixin_channel import Client, incoming, running, until

    from karen.channels.weixin import WeixinChannel, WeixinStore
    from karen.channels.weixin.api import API_URL
    from karen.channels.weixin.auth import Credentials
    from karen.observability import Observer

    agent, model, planner, worker = build_replay(tmp_path / "runs", "on")
    credentials = Credentials("fake-bearer", "bot-account", "owner", API_URL)
    store, client = WeixinStore(tmp_path / "weixin", credentials), Client()
    channel = WeixinChannel(
        agent=agent, client=client, store=store, credentials=credentials,
        initial_session=IntentSession(), observer=Observer(),
    )
    try:
        async with running(channel):
            for i, (prompt, expected) in enumerate([
                (FIRST, "定居农业"), (SECOND, BODY), (EDIT, REWRITE),
            ], 1):
                await client.batches.put({"msgs": [incoming(prompt, identifier=i)]})
                await until(lambda: any(
                    expected in item.get("text_item", {}).get("text", "")
                    and flags["context_token"] == f"context-{i}"
                    for _, item, flags in client.sent
                ))
        assert not channel.manager.tasks
        assert not planner.requests and not worker.requests
        assert [r.role for r in model.requests] == ["intent_router", "intent_response"] * 3
    finally:
        store.close()


async def test_intervening_command_disables_rewrite_candidate_for_stale_source(tmp_path):
    from karen.task import TaskInteraction

    agent, model, planner, _ = build_replay(tmp_path / "runs", "on")
    manager = TaskManager(agent)
    try:
        chat = TaskInteraction(manager, IntentSession())
        await chat.accept_input(FIRST)
        assert await chat.accept_input(SECOND) == BODY
        await chat.accept_input("/tasks")
        await chat.accept_input(EDIT)
        await manager.drain()
        candidates = [req for req in model.requests if req.role == "intent_router"]
        assert "conversation_rewrite" not in candidates[-1].output_schema["properties"]
        assert len(planner.requests) == 1
    finally:
        await manager.close()


@pytest.mark.parametrize("configured,expected", [
    (None, "on"), ("on", "on"), ("off", "off"), ("shadow", "shadow"),
    ("invalid", "off"), ("", "off"),
])
def test_cli_fast_path_mode(monkeypatch, configured, expected):
    from karen.cli import _text_fast_path_mode

    if configured is None:
        monkeypatch.delenv("KAREN_TEXT_FAST_PATH", raising=False)
    else:
        monkeypatch.setenv("KAREN_TEXT_FAST_PATH", configured)
    assert _text_fast_path_mode() == expected
