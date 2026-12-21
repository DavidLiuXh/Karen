import json

import pytest

from karen.context.passages import narrative
from karen.intent.recognizer import HistoricalRoutingCandidate, IntentSession, Message
from karen.task.historical import implicit_task_evidence, implicit_topic_cues
from karen.task.ownership import adjudicate, recall_exchanges, search_for

MACHINERY = json.dumps({"artifacts": [{
    "path": "/synthetic/UNRELATED_DELIVERY_METADATA.json",
    "node_id": "render", "attempt": 1, "commit_state": "committed",
}]})
PADDING = "这段是目录和背景介绍，不回答该问题。\n" * 130
CASES = [
    ("龙山文化有哪几类？", "龙山文化出现在教科书的目录。", "龙山文化分为不同区域类型；中原龙山与海岱龙山不宜混用。", "中原龙山"),
    ("存储引擎有哪些类型？", "存储引擎是本书的章节名称。", "存储引擎可分为日志结构型和页式；前者以顺序写入为主。", "日志结构型"),
    ("待办调度为什么重复发送？", "待办调度是一个常见模块。", "待办调度重复发送是因为重试没有复用幂等键，所以同一事件入队两次。", "幂等键"),
    ("圆周角定理的例题怎么构造？", "圆周角定理出现在本章目录。", "构造圆周角定理例题时，先固定一条弦，再在同侧圆弧取两点，最后比较两个角。", "同侧圆弧"),
    ("How does DeltaMerge recover after restart?", "DeltaMerge was on the meeting agenda.", "After restart, DeltaMerge checks a durable journal first, then reloads the committed manifest.", "durable journal"),
    ("What types of PassageIndex are supported?", "PassageIndex was on today's agenda.", "PassageIndex can be classified into sparse and dense indexes; these types use different scoring.", "sparse and dense"),
]


def session(question, answer):
    return IntentSession(messages=(Message(role="user", content=question),
                                   Message(role="assistant", content=answer)), reply=answer)


@pytest.mark.parametrize("q,decoy,proof,expected", CASES)
@pytest.mark.parametrize("position", ("early", "middle", "late", "inside_long_block"))
@pytest.mark.parametrize("mode", ("legacy_path", "v2_path"))
def test_question_dimension_retains_original_evidence_not_machine_tail(q, decoy, proof, expected, position, mode):
    if position == "early":
        answer = proof + "\n" + decoy + "\n" + PADDING
    elif position == "middle":
        answer = decoy + "\n" + PADDING + proof + "\n" + PADDING
    elif position == "late":
        answer = decoy + "\n" + PADDING + proof
    else:
        answer = decoy + "\n" + "无关背景。" * 140 + proof + "无关尾部。" * 140
    answer += "\n" + MACHINERY
    s = session(q, answer)
    if mode == "legacy_path":
        _, hit = implicit_task_evidence(implicit_topic_cues(q), s, query=q)
    else:
        _, hit = recall_exchanges(search_for(q), s)
    assert hit and hit[0]["answer_index"] == 1
    actual = hit[0]["answer"]
    assert expected in actual
    assert "UNRELATED_DELIVERY_METADATA" not in actual
    assert len(actual.encode()) <= 640
    assert all(t.strip("…") in answer for t in actual.split("\n[…]\n"))
    assert s.messages[-1].content == answer


@pytest.mark.parametrize("line", [
    '{"artifacts": ["user example"]}',
    '{"artifacts": [{"path":"example.csv"}]}',
    '{"artifacts": [{"path":"x","node_id":"n","attempt":true,"commit_state":"committed"}]}',
    chr(96)*3 + 'json\n' + MACHINERY + '\n' + chr(96)*3,
    MACHINERY + '\n以上是用户读取的业务数据。',
])
def test_user_structured_prose_not_removed(line):
    text = "业务正文。\n" + line
    assert narrative(text) == text


def test_implicit_evidence_does_not_score_keywords_from_delivery_metadata():
    q = "SyntheticReportMarker 是什么？"
    artifacts = MACHINERY.replace("UNRELATED_DELIVERY_METADATA", "SyntheticReportMarker")
    s = session("没有提过该名称", "这是一条普通答复。\n" + artifacts)
    assert implicit_task_evidence(implicit_topic_cues(q), s, query=q) == (0, [])
    assert recall_exchanges(search_for(q), s) == (0, [])


@pytest.mark.parametrize("kind,owner,ambiguous,indices,expected", [
    ("unrelated", None, False, [], "independent"),
    ("same_domain_but_multiple", None, True, [], "clarify"),
    ("invented_anchor", 1, False, [13], "independent"),
    ("landed_scope", 1, False, [1], "attach"),
    ("uncertain_one_candidate", None, True, [], "independent"),
])
def test_projection_cannot_override_explicit_ownership_outcomes(kind, owner, ambiguous, indices, expected):
    raw = HistoricalRoutingCandidate(input_types=["question"], handling="respond",
                                    task_relation="continue" if owner else "new", reason=kind,
                                    conversation_answer=True, history_owner=owner, history_ambiguous=ambiguous,
                                    history_answer_indices=indices, history_basis="scope" if owner else None)
    visible = [(1, {1})] if kind == "uncertain_one_candidate" else [(2, {1}), (1, {3})]
    assert adjudicate(raw, visible).outcome == expected



def test_adjacent_sentence_can_supply_answer_without_repeating_query_term():
    from karen.context.passages import passage_excerpt
    answer = PADDING + "\n\n龙山文化不能视为单一地区文化。中原龙山和海岱龙山有各自的分期。\n\n" + PADDING
    excerpt = passage_excerpt(answer, {"龙山文化": 16}, "龙山文化典型的器物有哪些？")
    assert "中原龙山和海岱龙山" in excerpt


@pytest.mark.parametrize("kind", ("partial_json", "extra_root_key", "different_state", "missing_node_id", "user_data_list"))
def test_only_known_delivery_manifest_shape_is_removed(kind):
    samples = {
        "partial_json": '{"artifacts":',
        "extra_root_key": MACHINERY[:-1] + ', "summary":"a user data field"}',
        "different_state": MACHINERY.replace("committed", "example"),
        "missing_node_id": MACHINERY.replace('"node_id": "render", ', ""),
        "user_data_list": '{"artifacts": [1, 2, 3]}',
    }
    original = "这是正文里的数据示例。\n" + samples[kind]
    assert narrative(original) == original


@pytest.mark.parametrize("fence", (chr(96) * 3, "~" * 3, chr(96) * 4))
def test_manifest_shaped_example_inside_unclosed_code_fence_is_not_metadata(fence):
    original = "这是用户写的代码示例。\n" + fence + "json\n" + MACHINERY
    assert narrative(original) == original


@pytest.mark.parametrize("status", ("committed", "staged", "discarded"))
@pytest.mark.parametrize("count", (1, 2))
def test_delivery_metadata_keeps_complete_original_prose(status, count):
    original = "第一段有中文和 emoji 🧭。\n\n第二段保留了 640 字节以内的证据。"
    text = original + ("\n" + MACHINERY.replace("committed", status)) * count
    assert narrative(text) == original


@pytest.mark.parametrize("budget", (96, 192, 320, 640))
@pytest.mark.parametrize("name", ("分桶策略", "DeltaMerge", "A/B placement 🧭"))
def test_long_ownership_excerpt_obeys_utf8_budget_without_inventing_text(budget, name):
    from karen.context.passages import passage_excerpt
    raw = "🧭history buffer，原始文本；" * 200 + name + " 的规则是依据可共享的父目录。\n"
    out = passage_excerpt(raw, {name.lower(): 16}, "如何选择？", limit=budget)
    assert name in out and len(out.encode("utf-8")) <= budget
    assert out.strip("…") in raw


async def test_long_answer_with_delivery_manifest_writes_scope_followup_to_original_id(tmp_path):
    from types import SimpleNamespace

    from dynamic_graph import FakeModelClient, ModelResponse
    from test_historical_task_routing import ownership, reply, seed

    from karen import IntentRecognizer, Karen
    from karen.context.todos import TODO_USER_INPUT
    from karen.task import TaskInteraction, TaskManager
    from karen.task.storage import TaskStore

    target = "了解区域文化的演变"
    answer = ("龙山文化在研究的讨论范围内。\n" + PADDING
              + "\n中原龙山与海岱龙山有各自分区和分期。龙山文化不能视为全国统一的单一类型。\n"
              + PADDING + "\n" + MACHINERY)
    class EvidenceBoundModel(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            if request.role != "intent_router":
                return ModelResponse(reply("按不同地区理解。"))
            slate = request.input_data["historical_candidates"]
            cand = next(x for x in slate if x["title"] == target)
            assert any("中原龙山" in e["answer"] and "海岱龙山" in e["answer"] for e in cand["exchanges"])
            assert "UNRELATED_DELIVERY_METADATA" not in str(slate)
            return ModelResponse({**ownership(cand["choice"], (1,)), "history_basis": "scope"})

    store = TaskStore(tmp_path)
    seed(store, "cafe0011", target, answer)
    seed(store, "cafe0022", "黑陶艺术", "城子崖是龙山文化遗址，可见黑陶。")
    model = EvidenceBoundModel()
    agent = Karen(intent=IntentRecognizer(model), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    text = "龙山文化有哪几类？"
    try:
        await ui.accept_input(text, source=TODO_USER_INPUT)
        await manager.drain()
        assert ui.submitted_task_id == "cafe0011"
        rows = list(store.history("cafe0011"))
        assert len(rows) == 2 and rows[-1]["state"] == "completed" and rows[-1]["text"] == text
        assert len(list(store.history("cafe0022"))) == 1
        assert sum(req.role == "intent_router" for req in model.requests) == 1
        assert store.session("cafe0011").messages[1].content == answer
    finally:
        await manager.close()
        store.close()



def test_focused_task_uses_same_prose_projection_and_keeps_original_indices():
    from karen.intent.ownership import project_task_ownership
    raw = session("研究目录分片", "目录分片是下面的主题。\n\n" + PADDING +
                  "\n\n目录分片可分为目录级分组和按条目分桶两种；先确定并行单位，再观察热点。\n\n" +
                  PADDING + "\n" + MACHINERY)
    evidence = project_task_ownership(raw.messages, "目录分片有哪些类型？")
    assert evidence.candidate_answer_indices == [1]
    assert "按条目分桶" in evidence.messages[1]["content"]
    assert "UNRELATED_DELIVERY_METADATA" not in evidence.messages[1]["content"]
    assert "UNRELATED_DELIVERY_METADATA" in raw.messages[1].content

@pytest.mark.parametrize("subject,query,incidental,proof", [
    ("青溪台", "介绍下青溪台史前遗址的情况",
     "其他区域的史前遗址证据有限，青溪台等遗址尚需补充资料。",
     "青溪台二期转向河谷农业；青溪台三期又出现新区聚落，青溪台的这两期说明了河谷利用的变化。"),
    ("归档栈", "介绍下归档栈存储系统的情况",
     "其他存储系统的使用情况各有不同，归档栈等也在清单中。",
     "归档栈先封存清单再上传对象；归档栈恢复时重读已完成的清单，归档栈因此可恢复部分写入。"),
    ("TileGate", "Explain the status of the TileGate scheduler",
     "The status of the scheduler is not in the agenda; TileGate is mentioned among others.",
     "TileGate leases jobs before enqueueing them; TileGate renews the lease if the queue stalls, and TileGate rejects stale completions."),
])
def test_focused_projection_preserves_a_substantive_subtopic(subject, query, incidental, proof):
    from karen.intent.ownership import project_task_ownership

    answer = (PADDING + "\n\n" + incidental + "\n\n" + proof + "\n\n" + PADDING).strip()
    s = session("解释这个大主题的变化", answer)
    projection = project_task_ownership(s.messages, query)
    excerpt = projection.messages[1]["content"]
    assert proof in excerpt and subject in excerpt
    assert len(excerpt.encode()) <= 1024
    assert projection.candidate_answer_indices == [1]
    assert s.messages[1].content == answer
