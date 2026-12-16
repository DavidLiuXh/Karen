from dynamic_graph import FakeModelClient

from karen import IntentRecognizer, IntentSession
from karen.intent.recognizer import Message


async def test_ownership_projection_keeps_named_object_in_middle():
    generic = "讨论地域格局，分期口径与年代概念有多种解释。\n"
    answer = generic * 90 + "可核对的例子包括海生不浪及西王村类型。\n" + generic * 90
    pairs = [
        ("仰韶以后进入什么时期？", answer),
        ("能帮我整理参考资料吗？", "已经列出两份资料。"),
        ("中期和早期是否有吞并关系？", "现有资料不足以证明此说。"),
    ]
    history = tuple(Message(role=role, content=text) for pair in pairs
                    for role, text in zip(("user", "assistant"), pair))
    model = FakeModelClient([{
        "input_types": ["question"], "handling": "assess", "task_relation": "continue",
        "conversation_answer": False, "reason": "测试旧轮锚点", "task_answer_index": 1,
    }])
    session = IntentSession(messages=history, reply=pairs[-1][-1])
    result = await IntentRecognizer(model).classify(session, "海生不浪属于龙山时期还是仰韶时期？")
    assert result.task_answer_index == 1 and result.handling == "assess"
    pending = model.requests[0].input_data["pending_task"]
    excerpt = pending["messages"][1]["content"]
    assert "海生不浪及西王村类型" in excerpt
    assert len(excerpt.encode()) <= 1024
    assert pending["candidate_answer_indices"][0] == 1
    assert session.messages[1].content == answer.strip()


def test_middle_excerpt_keeps_original_bytes_and_does_not_expand_budget():
    from karen.intent.ownership import project_task_ownership

    prefix = "开头标记：" + "这是上下文。" * 240
    suffix = "终点说明。" * 160 + "结尾标记"
    body = prefix + "Do NOT publish alpha.md until consent is recorded. " + suffix
    history = (Message(role="user", content="先把两份文档归档"),
               Message(role="assistant", content=body))
    evidence = project_task_ownership(history, "请核对 alpha.md 的发布要求。")
    excerpt = evidence.messages[1]["content"]
    assert excerpt.startswith("开头标记：") and excerpt.endswith("结尾标记")
    assert "Do NOT publish alpha.md until consent is recorded." in excerpt
    assert all(span in body for span in excerpt.split("\n[…省略中段…]\n"))
    assert len(excerpt.encode()) <= 1024
    assert evidence.focused_answer_indices == [1]
    assert evidence.candidate_answer_indices == [1]


def test_independent_query_keeps_existing_excerpt():
    from karen.context.contracts import decision_excerpt
    from karen.intent.ownership import project_task_ownership

    history = (Message(role="user", content="Explain the Roman Republic"),
               Message(role="assistant", content="The senate. " * 400))
    evidence = project_task_ownership(history, "Python asyncio")
    assert evidence.messages[1]["content"] == decision_excerpt(history[1].content, 1024)
    assert evidence.focused_answer_indices == []


def test_all_ownership_cases_have_valid_anchor_and_bounded_projection():
    import json
    from pathlib import Path

    from karen.intent.ownership import project_task_ownership

    rows = json.loads((Path(__file__).parent / "fixtures/task_ownership_cases.json").read_text())
    for row in rows:
        history = []
        for i, (question, answer) in enumerate(row["history"]):
            padding = "概述与背景资料。\n" * 180 if row.get("padded_index") == i else ""
            history.extend((Message(role="user", content=question),
                            Message(role="assistant", content=padding + answer + padding)))
        evidence = project_task_ownership(tuple(history), row["text"])
        assert [m["role"] for m in evidence.messages] == [m.role for m in history], row["id"]
        assert all(len(x["content"].encode()) <= 1024 for x in evidence.messages[1::2]), row["id"]
        if row["anchor"] is not None:
            assert row["anchor"] in evidence.candidate_answer_indices, row["id"]
            if "padded_index" in row:
                assert row["anchor"] in evidence.focused_answer_indices, row["id"]
