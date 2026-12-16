"""Exercise task admission with and without a current deliverable referent."""
import pytest
from dynamic_graph import ModelResponse

from karen import IntentRecognizer, IntentSession, TaskTurn
from karen.intent.recognizer import Message
from karen.task import TaskInteraction, TaskManager


class FocusedRouter:
    def __init__(self):
        self.requests = []

    async def generate(self, request):
        self.requests.append(request)
        context = request.input_data.get("pending_task") or {}
        anchor = context.get("latest_exchange_indices")
        last_question = context["messages"][anchor[0]]["content"] if anchor else ""
        independent = request.input_data["text"] == "另一个问题：分析这份成本表"
        return ModelResponse({
            "input_types": ["task_request"], "handling": "assess",
            "task_relation": "continue" if "论文" in last_question and not independent else "new",
            "conversation_answer": False,
            "reason": "当前任务的最近交付提供对象" if anchor else "待核对象",
        })


class CompletedAgent:
    def __init__(self):
        self.model = FocusedRouter()
        self.intent = IntentRecognizer(self.model)
        self.calls = []

    async def advance(self, session, text, **kwargs):
        self.calls.append((session, text, kwargs))
        reply = {
            "先保存旧提纲": "已保存 display.html。",
            "目前有哪些代表性论文？": "论文甲：公开全文。论文乙：可读摘要，但未找到可下载全文。",
        }.get(text, "收到后续请求。")
        session = session.next_turn()
        return TaskTurn(session.model_copy(update={
            "messages": (*session.messages, Message(role="user", content=text)), "reply": reply,
        }))


@pytest.mark.parametrize(("text", "should_continue"), [
    ("是否可以帮我下载？", True),
    ("把它们整理成表格。", True),
    ("另一个问题：分析这份成本表", False),
])
async def test_completed_task_anchors_elliptical_followup_without_pin(text, should_continue):
    agent = CompletedAgent()
    manager = TaskManager(agent)
    ui = TaskInteraction(manager, IntentSession())
    try:
        ui.accept("/new 先保存旧提纲")
        await manager.drain()
        task_id = ui.focus
        await ui.accept_input(f"/use {task_id}")
        await ui.accept_input("目前有哪些代表性论文？")
        await manager.drain()
        assert not ui.explicit_focus  # /use retains its established one-input behavior.
        await ui.accept_input(text)
        await manager.drain()
        router_input = agent.model.requests[-1].input_data["pending_task"]
        indices = router_input["latest_exchange_indices"]
        assert indices == [len(router_input["messages"])-2, len(router_input["messages"])-1]
        assert router_input["messages"][indices[-1]]["content"].startswith("论文甲")
        session, received, args = agent.calls[-1]
        assert received == text
        assert (args["task_id"] == task_id) is should_continue
        assert (len(manager.tasks) == 1) is should_continue
        if should_continue:
            assert "论文甲" in session.messages[-1].content
        else:
            assert not session.messages
        assert len(agent.model.requests) == 1
    finally:
        await manager.close()
