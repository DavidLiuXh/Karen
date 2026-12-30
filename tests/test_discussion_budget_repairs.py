from datetime import UTC, datetime, timedelta
from types import SimpleNamespace as NS

import pytest

from karen.context.contracts import ContextEvent, TimeRange
from karen.context.retrieval import discussion_exchanges, fit_history_messages
from karen.context.storage import Storage, encode
from test_context import event, memory, query

NOW = datetime(2026, 12, 30, tzinfo=UTC)


class DurableFixture:
    def __init__(self, path):
        self.storage = Storage(path)
        self.storage.initialize()
        self.sequence = 0
        self.reads = []

    async def _io(self, fn, **kwargs):
        return fn(**kwargs)

    async def load_event(self, event_id, **kwargs):
        self.reads.append(event_id)
        return self.storage.load_event(event_id, **kwargs)

    def append(self, role, content, *, project=None, request="prior", conversation="c"):
        self.sequence += 1
        event = ContextEvent(
            conversation_id=conversation, request_id=request, event_type=role,
            event_id=f"event-{self.sequence}", occurred_at=NOW - timedelta(days=1) + timedelta(seconds=self.sequence),
            timezone="UTC", project_id=project, payload={"content": content},
        )
        self.storage.append(event, self.sequence, event.occurred_at, derived="skipped")
        return event

    def pair(self, question, answer, **kwargs):
        return self.append("user_message", question, **kwargs), self.append("assistant_message", answer, **kwargs)


def selection(event, *, excluded=(), before=NOW, start=None, end=None, project=None):
    query = NS(text="我们讨论过 Raft 的哪些方面？", exclude_event_ids=list(excluded),
               request_id="new", project_id=project, current_time_utc=NOW)
    time_range = TimeRange(start=start, end=end) if start is not None else None
    analysis = NS(entities=["Raft"], time_range=time_range,
                  time_mode="known_at" if before != NOW else "unspecified", at=before)
    memory = NS(layer="m2", verification_state="supported", request_id=event.request_id,
                scope=NS(kind="global", project_id=None), text="Raft 恢复日志",
                sources=[NS(event_id=event.event_id, source_role="user", occurred_at=event.occurred_at,
                            quote=event.payload["content"])])
    return query, analysis, {"m": memory}


@pytest.mark.parametrize("noise", ["metadata", "pairs"])
async def test_exact_early_discussion_survives_newer_noise(tmp_path, noise):
    fixture = DurableFixture(tmp_path)
    q, a = fixture.pair("Raft 如何恢复日志？", "从匹配索引开始重放。")
    for i in range(13):
        if noise == "metadata":
            fixture.append("goal_created", f"内部事件{i}")
        else:
            fixture.pair(f"背景问题 {i}", f"无关回答 {i}")
    exchanges, partial = await discussion_exchanges(fixture, *selection(q))
    assert any(e["user_event_id"] == q.event_id and e["reply_event_id"] == a.event_id
               for e in exchanges)
    assert partial == (noise == "pairs")
    assert len(fixture.reads) <= 12


def test_fit_history_retains_tail_conclusion():
    original = [{"event_id":"a","role":"assistant","source":{"event_id":"a"},
                 "content":"背景介绍"*1200+"\n唯一验证结论：超时设为42秒。", "truncated":False}]
    result = fit_history_messages(original, 1024)
    assert result and "42秒" in result[0]["content"]
    assert result[0]["source"] == original[0]["source"]
    assert result[0]["truncated"] and len(encode(result).encode()) <= 1024


async def test_discussion_never_pairs_across_exclusions_or_conversation(tmp_path):
    fixture = DurableFixture(tmp_path)
    q, a = fixture.pair("Raft 旧配置？", "Raft 从旧配置启动。")
    hidden = fixture.append("user_message", "Raft 已删除的问题")
    blocked = fixture.append("assistant_message", "Raft 不应关联到之前的问题。")
    foreign_q, foreign_a = fixture.pair("Raft 私密问题", "Raft 私密回答", project="other")
    orphan = fixture.append("assistant_message", "Raft 不同会话的答复", conversation="other")
    valid_q, valid_a = fixture.pair("Raft 新配置？", "Raft 现在启动。")
    exchanges, partial = await discussion_exchanges(fixture, *selection(q, excluded=(hidden.event_id,)))
    pairs = {(item["user_event_id"], item["reply_event_id"]) for item in exchanges}
    assert pairs == {(q.event_id, a.event_id), (valid_q.event_id, valid_a.event_id)}
    assert all("私密" not in str(item) for item in exchanges)
    assert not partial


async def test_pair_boundary_applies_before_limit_without_crossing_time(tmp_path):
    fixture = DurableFixture(tmp_path)
    q, a = fixture.pair("Raft 早期问题？", "Raft 原答。")
    q2, a2 = fixture.pair("Raft 范围外问题？", "Raft 未来答复。")
    exchanges, partial = await discussion_exchanges(fixture, *selection(
        q, before=q2.occurred_at, start=q.occurred_at, end=q2.occurred_at))
    assert {(e["user_event_id"], e["reply_event_id"]) for e in exchanges} == {(q.event_id, a.event_id)}
    assert not partial


@pytest.mark.parametrize("body", ["背景"*2500, "background "*900, '路径\\\\\"\n'*900])
def test_relevant_middle_and_end_survive_repeated_fit_with_actual_byte_bounds(body):
    from karen.context.retrieval import history_excerpt

    quote = "明确订正：Quasar 的超时为 42 秒。"
    text = "原始开头。" + body + quote + body + "最终结论必须使用补丁。"
    original = [{"event_id":"a", "content":text, "source":{"event_id":"a", "pointer":"/payload/content"},
                 "truncated":False, "role":"assistant"}]
    first = fit_history_messages(original, 2400, query="Quasar 超时是多少？",
                                 cited_quotes={"a":[quote]})
    result = fit_history_messages(first, 1024, query="Quasar 超时是多少？", originals={"a":text},
                                 cited_quotes={"a":[quote]})
    assert result and quote in result[0]["content"]
    assert "最终结论必须使用补丁。" in result[0]["content"]
    assert "原始开头。" in result[0]["content"]
    assert result[0]["source"] == original[0]["source"]
    assert len(encode(result).encode()) <= 1024 and result[0]["truncated"]
    assert all(part in text for part in result[0]["content"].split("\n[…]\n"))
    assert history_excerpt(quote, 2400) == quote
    assert original[0]["content"] == text and original[0]["truncated"] is False


def test_query_only_middle_focus_and_tight_budget():
    from karen.context.retrieval import history_excerpt

    text = "head end marker? " + "noise "*700 + "Deltamerge: persistent journal replay fixes crash recovery." + "repeat "*700 + "tail conclusion."
    packed = history_excerpt(text, 360, query="How does Deltamerge recover?")
    assert "persistent journal replay fixes crash recovery." in packed
    assert len(packed) <= 360
    source = {"event_id":"a", "role":"assistant", "content":text, "truncated":False,
              "source":{"event_id":"a", "pointer":"/payload/content"}}
    assert fit_history_messages([source], 1, query="Deltamerge") == []


async def test_discussion_answer_retains_cited_middle_with_same_byte_limit(tmp_path):
    fixture = DurableFixture(tmp_path)
    q, a = fixture.pair("Raft 日志恢复？",
                        "背景"*1000 + "Raft 恢复日志时必须验证匹配索引。" + "其他内容"*1000)
    query, analysis, mem = selection(q)
    mem["m"].sources.append(NS(event_id=a.event_id, source_role="assistant",
                               occurred_at=a.occurred_at, quote="Raft 恢复日志时必须验证匹配索引。"))
    exchanges, partial = await discussion_exchanges(fixture, query, analysis, mem)
    assert exchanges and "Raft 恢复日志时必须验证匹配索引。" in exchanges[0]["answer"]
    assert partial and len(exchanges[0]["answer"].encode()) <= 680


async def test_selected_history_keeps_decisive_original_middle_in_router_and_answer(memory):
    service, model = memory
    proof = "Deltamerge restart uses a persistent journal and fencing token."
    body = "开头：" + "背景介绍" * 1200 + proof + "其他背景" * 1200 + "尾部。"
    async with service.foreground():
        service.submit(event("请介绍 Deltamerge 恢复", request="old-task"))
        actual = event(body, request="old-task", kind="assistant_message")
        service.submit(actual)
        # Foreign raw conversation content must remain invisible even when
        # it shares the explicit topic and the same conversation identifier.
        service.submit(event("Deltamerge foreign project marker", request="other-project").model_copy(
            update={"project_id":"foreign"}))
        model.dependency, model.history_status = "needed", "selected"
        result = await service.recall(query("Deltamerge restart journal?"))
        rerank = next(r for r in model.requests if r.role == "memory_rerank")
        preview = next(e["payload_preview"] for e in rerank.input_data["history_candidates"]
                       if e["event_id"] == actual.event_id)
        assert proof in preview and len(preview.encode()) <= 600
        assert "foreign project marker" not in str(rerank.input_data["history_candidates"])
        answer = next(m for m in result.history.messages if m["event_id"] == actual.event_id)
        assert proof in answer["content"] and answer["truncated"]
        assert answer["source"]["event_id"] == actual.event_id
        assert not result.history.complete and "HISTORY_BUDGET_LIMIT" in result.degradations
        assert len(encode(result.context()).encode()) <= 12 * 1024


@pytest.mark.parametrize("limit", range(1, 21))
def test_short_excerpt_always_respects_character_cap(limit):
    from karen.context.retrieval import history_excerpt

    body = "The beginning " + "noise"*30 + "middle cue" + "noise"*30 + "end"
    excerpt = history_excerpt(body, limit, query="middle cue")
    assert len(excerpt) <= limit


def test_packer_preserves_unindexed_archive_role_content_messages():
    original = [{"role":"user", "content":"archive question"},
                {"role":"assistant", "content":"background " * 1000 + "archive conclusion"}]
    result = fit_history_messages(original, 1024)
    assert "archive conclusion" in result[1]["content"]
    assert result[1]["truncated"] and len(encode(result).encode()) <= 1024
    assert all("event_id" not in message for message in result)
    assert len(original[1]["content"]) > 1024


def test_unindexed_archive_middle_result_is_query_selected():
    body = "background " * 3500 + "唯一订正：Proxima timeout 为 42 秒。" + " background" * 3500
    original = [{"role":"user","content":"之前报告的核对结果"},
                {"role":"assistant","content":body}]
    result = fit_history_messages(original, 48 * 1024, query="Proxima timeout 是多少？")
    assert "Proxima timeout 为 42 秒" in result[1]["content"]
    assert result[1]["truncated"] and len(encode(result).encode()) <= 48 * 1024
    assert all("event_id" not in message for message in result)
