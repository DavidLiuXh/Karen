from datetime import UTC, datetime
import os
from types import SimpleNamespace

import pytest
from dynamic_graph import FakeModelClient
from dynamic_graph.models.client import ModelResponse
from karen import IntentRecognizer, Karen, TaskTurn
from karen.task import TaskInteraction, TaskManager
from karen.task.storage import TaskStore
from test_historical_task_routing import ownership, seed

from karen.intent.recognizer import IntentSession, Message
from karen.task.historical import implicit_task_evidence, implicit_topic_cues
from karen.task.history_recall import merge_ownership_candidates
from karen.task.ownership import recall_exchanges, recall_short_exchanges, search_for

CASES = [
    ("岑文澜", "介绍下岑文澜", "岑文澜研究古人群，主要方向是用古DNA重建迁徙。这项学术工作跨越多地。",
     "岑文澜的主要学术成就有哪些？", "岑文澜的相关图片", "岑文澜的公开照片可见于介绍页面。"),
    ("青垭坡", "介绍下青垭坡", "青垭坡是史前聚落，分期为河谷一期和台地二期，主要根据陶器组合。",
     "青垭坡的主要分期依据是什么？", "青垭坡的相关照片", "青垭坡的图片已在资料页列出。"),
    ("石纹栈", "介绍下石纹栈", "石纹栈是日志存储引擎，恢复时需要事务日志，主要依靠重放机制。",
     "石纹栈的主要恢复机制是什么？", "石纹栈的相关文档", "石纹栈的文档链接在官方网站。"),
]

def make_session(case):
    name, question, answer, query, later_q, later_a = case
    pairs = [(question, answer)] + [(later_q, later_a + str(i)) for i in range(4)]
    return IntentSession(messages=tuple(Message(role=role, content=text)
        for q, a in pairs for role, text in (("user",q),("assistant",a))))

@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("mode", ["legacy", "v2"])
def test_complementary_short_lane_cannot_be_discarded_by_repeated_primary(case, mode):
    session = make_session(case)
    query = case[3]
    score, primary = (implicit_task_evidence(implicit_topic_cues(query), session, query=query)
                      if mode == "legacy" else recall_exchanges(search_for(query), session))
    short_score, short = recall_short_exchanges(query, session)
    assert len(primary) == 3
    assert 1 in {e["answer_index"] for e in short}
    row = {"task_id":"same"}
    result = merge_ownership_candidates(
        [(score,row,None,session,primary)], [(short_score,row,None,session,short)], query)
    indices = [e["answer_index"] for e in result[0][-1]]
    assert len(indices) == 3
    assert 1 in indices
    assert 9 in indices
    assert all(e["answer"] in session.messages[e["answer_index"]].content for e in result[0][-1])



def seed_multiturn(store, task_id, case):
    full = make_session(case)
    # Mirror a task created from a prior direct chat: the title describes a
    # later narrow deliverable, while the original introduction is durable.
    for turn in range(1, 5):
        msgs = full.messages[:2 * (turn + 1)]
        session = full.model_copy(update={"messages":msgs, "reply":msgs[-1].content})
        turn_id = f"{task_id}-fixture-{turn}"
        store.enqueue(task_id, case[4], session, turn_id, msgs[-2].content,
                      datetime.now(UTC), turn)
        store.start(turn_id)
        store.settle(task_id, turn_id, session, "completed")
    return full


@pytest.mark.parametrize("case", CASES + [
    ("DeltaMerge", "Introduce DeltaMerge",
     "DeltaMerge introduced a novel log compaction approach with segmented replay.",
     "What are DeltaMerge's principal research achievements?",
     "DeltaMerge research announcement links", "DeltaMerge research announcement URL https://example.com/"),
])
@pytest.mark.parametrize("focused", [False, True])
@pytest.mark.parametrize("live", [False, True])
async def test_multiturn_recall_and_admission(tmp_path, monkeypatch, case, focused, live):
    if live and os.getenv("KAREN_OWNERSHIP_LIVE") != "1":
        pytest.skip("opt-in real router")
    monkeypatch.setenv("KAREN_OWNERSHIP_DECISION", "on")
    monkeypatch.setenv("KAREN_TASK_OWNERSHIP", "shadow")
    store = TaskStore(tmp_path)
    owner = "cafe0011"
    other = "cafe0022"
    name, question, answer, query, later_q, later_a = case
    seed_multiturn(store, owner, case)
    seed(store, other, "其他对象的调查", "其他对象的主要学术成就与研究背景。此处没有该对象。")
    if live:
        from karen.model.models import deepseek_client
        backend = deepseek_client()
    else:
        backend = None

    class Router(FakeModelClient):
        async def generate(self, request):
            self.requests.append(request)
            assert request.role == "intent_router"
            slate = request.input_data["historical_candidates"]
            row = next(c for c in slate if c["title"] == later_q)
            assert len(row["exchanges"]) <= 3
            early = next(e for e in row["exchanges"] if e["answer_index"] == 1)
            assert early["answer"] == answer
            if focused:
                assert any(e["answer_index"] == 9 for e in row["exchanges"])
            if backend:
                response = await backend.generate(request)
                print("LIVE", name, focused, response.payload, flush=True)
                return response
            return ModelResponse({
                **ownership(row["choice"], (1,)), "history_basis":"scope",
                "history_connections":[{"answer_index":1,"input_quote":query,"prior_quote":answer}],
            })

    router = Router()
    agent = Karen(intent=IntentRecognizer(router), engine=SimpleNamespace(list_capabilities=lambda: []))
    manager = TaskManager(agent, store=store)
    ui = TaskInteraction(manager, IntentSession())
    if focused:
        ui.focus = owner
    observed = []
    async def advance(session, text, **kwargs):
        observed.append((text, kwargs["routing"]))
        return TaskTurn(session.model_copy(update={
            "reply":"Synthetic follow-up",
            "messages":(*session.messages, Message(role="user",content=text),
                        Message(role="assistant",content="Synthetic follow-up")),
        }))
    monkeypatch.setattr(agent, "advance", advance)
    try:
        await ui.accept_input(query)
        await manager.drain()
        assert ui.submitted_task_id == owner
        assert len(router.requests) == 1
        assert observed and observed[0][0] == query
        assert len(list(store.history(owner))) == 5
        assert len(list(store.history(other))) == 1
    finally:
        await manager.close()
        store.close()


def test_full_primary_specific_coverage_is_not_displaced_by_generic_short_hits():
    from karen.task.history_recall import select_exchange_portfolio
    query = "DeltaMerge checkpoint lease replay"
    main = [{"answer_index":i,"question":q,"answer":a} for i,q,a in [
        (1,"DeltaMerge","DeltaMerge uses durable checkpoints"),
        (3,"checkpoint lease","checkpoint lease requires a fencing token"),
        (5,"replay","replay reconstructs state from the journal"),
    ]]
    duplicate = [{"answer_index":7,"question":"DeltaMerge","answer":"DeltaMerge appeared in a list"}]
    assert select_exchange_portfolio(main, duplicate, query) == main


@pytest.mark.parametrize("mode", ["legacy", "v2"])
def test_repeated_question_does_not_exclude_distinct_earlier_scope_in_single_lane(mode):
    query = "What are DeltaMerge's principal research achievements?"
    pairs = [("Introduce DeltaMerge", "DeltaMerge introduced a new log compaction approach.")]
    pairs += [("DeltaMerge research announcement links",
               "DeltaMerge research announcement link: https://example.com/"+str(i))
              for i in range(4)]
    session = IntentSession(messages=tuple(Message(role=role, content=text)
        for q,a in pairs for role,text in (("user",q),("assistant",a))))
    score, evidence = (implicit_task_evidence(implicit_topic_cues(query),session,query=query)
                       if mode == "legacy" else recall_exchanges(search_for(query),session))
    assert 1 in {e["answer_index"] for e in evidence}
    assert 9 in {e["answer_index"] for e in evidence}
    assert len(evidence) == 3

@pytest.mark.parametrize("mode", ["legacy", "v2"])
def test_same_query_cue_signature_cannot_crowd_out_different_original_pair(mode):
    query = "What are DeltaMerge's principal research achievements?"
    pairs = [("Introduce DeltaMerge", "DeltaMerge introduced a new log compaction approach.")]
    pairs += [(q, "DeltaMerge research announcement: https://example.com/"+str(i))
              for i,q in enumerate(["DeltaMerge research links", "Find research links for DeltaMerge",
                                    "Show DeltaMerge research links", "Where are DeltaMerge research links?"])]
    session = IntentSession(messages=tuple(Message(role=role, content=text)
        for q,a in pairs for role,text in (("user",q),("assistant",a))))
    _, evidence = (implicit_task_evidence(implicit_topic_cues(query),session,query=query)
                   if mode == "legacy" else recall_exchanges(search_for(query),session))
    assert 1 in {e["answer_index"] for e in evidence}
