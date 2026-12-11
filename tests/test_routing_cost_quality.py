"""The router must opt into the lightweight path; omission cannot skip evidence."""
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient
from pydantic import ValidationError

from karen import IntentRecognizer, IntentSession, Karen
from karen.intent import InputRouting
from karen.task import TaskInteraction, TaskManager


FIRST = "新石器时代与旧石器时代的区别是什么？"
SECOND = "那新石器时代挑一个有代表性的遗址呢？"
BASE = {"input_types": ["question"], "handling": "respond", "task_relation": "new", "reason": "测试路由"}


class RecordedModel(FakeModelClient):
    def __init__(self, payloads):
        super().__init__(payloads)
        self.calls = []

    async def generate(self, request):
        self.calls.append(request)
        return await super().generate(request)


async def test_provider_explicitly_requests_chat_decision_but_old_reply_is_safe():
    model = RecordedModel([BASE])
    routing = await IntentRecognizer(model).classify(IntentSession(), FIRST)
    request, = model.calls
    assert "conversation_answer" in request.output_schema["required"]
    assert "default" not in request.output_schema["properties"]["conversation_answer"]
    assert request.output_schema["properties"]["conversation_answer"]["type"] == "boolean"
    assert routing.conversation_answer is False


@pytest.mark.parametrize("question", [
    "我以前跟你说过的爱好是什么？", "我当前定了哪些规则？", "今天有最新的考古发现吗？",
])
async def test_evidence_dependent_questions_do_not_inherit_the_chat_shortcut(question):
    model = RecordedModel([BASE])
    routing = await IntentRecognizer(model).classify(IntentSession(), question)
    assert routing.conversation_answer is False


@pytest.mark.parametrize("policy", [
    {"input_types": ["task_request"], "handling": "assess"},
    {"input_types": ["question", "task_request"], "handling": "assess"},
    {"capability_question": True},
])
def test_direct_conversation_flag_cannot_replace_task_or_capability_routes(policy):
    with pytest.raises(ValidationError):
        InputRouting.model_validate({**BASE, **policy, "conversation_answer": True})


async def test_two_knowledge_questions_each_use_one_route_and_one_answer_without_recall():
    model = RecordedModel([
        {**BASE, "conversation_answer": True},
        {"decision": {"outcome": "reply", "answer": "以磨制石器、农业和定居为典型变化。"}},
        {**BASE, "task_relation": "continue", "conversation_answer": True},
        {"decision": {"outcome": "reply", "answer": "例如中国的半坡遗址。"}},
    ])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    manager = TaskManager(agent)
    try:
        interaction = TaskInteraction(manager, IntentSession())
        assert "农业" in await interaction.accept_input(FIRST)
        assert "半坡" in await interaction.accept_input(SECOND)
        assert [r.role for r in model.calls] == ["intent_router", "intent_response"] * 2
        assert FIRST in str(model.calls[-1].input_data)
        assert not manager.tasks
    finally:
        await manager.close()


async def test_independent_question_does_not_consume_unrelated_pending_task():
    from karen.intent.recognizer import ClarificationItem, Message

    model = RecordedModel([
        {**BASE, "conversation_answer": True},
        {"decision": {"outcome": "reply", "answer": "旧石器时代以打制石器为主。"}},
    ])
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace())
    manager = TaskManager(agent)
    session = IntentSession()
    pending = session.new_request().model_copy(update={
        "messages": (Message(role="user", content="汇总项目数据"),),
        "clarification_items": (
            ClarificationItem(question_id="project", text="哪个项目？", asked_after=1),
        ),
    })
    task = manager.restore_waiting(pending)
    try:
        interaction = TaskInteraction(manager, session)
        assert "打制石器" in await interaction.accept_input(FIRST)
        assert "waiting_tasks" in model.calls[0].input_data
        assert list(manager.tasks) == [task.task_id]
        assert task.state == "waiting"
        assert manager.session_for(task).questions == ("哪个项目？",)
        assert interaction.pending is None
    finally:
        await manager.close()
