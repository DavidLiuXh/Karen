"""Regression: metadata-free shortlist and complementary task lanes."""
import json
from datetime import UTC, datetime, timedelta

import pytest
from test_ownership_content_recall import add_turn

from karen.context.passages import narrative
from karen.intent.ownership import MAX_HISTORY_ALTERNATIVES
from karen.task.historical import implicit_topic_cues
from karen.task.history_recall import lookup_terms, merge_ownership_candidates
from karen.task.ownership import recall_short_exchanges, search_for
from karen.task.storage import TaskStore

QUERY = "青垭坡的主要分期依据是什么？"


def manifest(text):
    return json.dumps({"artifacts": [{
        "path": f"/tmp/{text}.pdf", "node_id": "render", "attempt": 1,
        "commit_state": "committed",
    }]}, ensure_ascii=False)


@pytest.mark.parametrize("terminal", ["completed", "failed"])
def test_internal_artifact_filenames_cannot_consume_shortlist_lanes(tmp_path, terminal):
    store = TaskStore(tmp_path)
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=45)
        original = add_turn(store, "owner", "介绍青垭坡", "分期依据主要来自陶器组合。", old)
        if terminal == "failed":
            add_turn(store, "owner", "第二次尝试", "未完成。", old, 2,
                     session=original, state=terminal)
        for i in range(16):
            answer = "操作完成。\n" + manifest(QUERY)
            assert narrative(answer) == "操作完成。"
            session = add_turn(store, f"d{i:02}", f"无关的文件处理 {i}", answer, now)
            assert recall_short_exchanges(QUERY, session) == (0, [])
            if terminal == "failed":
                add_turn(store, f"d{i:02}", "第二次尝试", "未完成。", now, 2,
                         session=session, state=terminal)
        lanes = lookup_terms(QUERY, implicit_topic_cues(QUERY), search_for(QUERY), None, grounded=True)
        rows = store.recent_history_candidates(
            project=None, channel="cli", after=now - timedelta(days=30), evidence_terms=lanes,
        )
        assert "owner" in {row["task_id"] for row in rows}
        assert len(rows) <= 9  # only the genuine owner plus the existing recent fallback
    finally:
        store.close()


@pytest.mark.parametrize("terminal", ["completed", "failed"])
@pytest.mark.parametrize("kind", ["plain", "code_fence", "user_message", "unrecognized_json"])
def test_shortlist_preserves_original_nonmanifest_text(tmp_path, terminal, kind):
    store = TaskStore(tmp_path)
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=45)
        user, assistant = "记录", "普通答复。"
        if kind == "plain":
            assistant = "这份阶段报告是 /tmp/blue_slate_unique.pdf。"
        elif kind == "code_fence":
            assistant = "下面是示例：\n```json\n" + manifest("blue_slate_unique")
        elif kind == "unrecognized_json":
            assistant = "下面是示例：\n" + json.dumps({"artifacts": [{"path": "/tmp/blue_slate_unique.pdf"}]})
        else:
            user = "请查看示例：\n" + manifest("blue_slate_unique")
        original = add_turn(store, "owner", user, assistant, old)
        if terminal == "failed":
            add_turn(store, "owner", "另一次", "失败。", old, 2, session=original, state=terminal)
        rows = store.recent_history_candidates(
            project=None, channel="cli", after=now - timedelta(days=30),
            evidence_terms=(("blue_slate_unique",), ()),
        )
        assert {row["task_id"] for row in rows} == {"owner"}
    finally:
        store.close()


def candidate(task, score, question, answer):
    return score, {"task_id": task}, None, None, [
        {"answer_index": 1, "question": question, "answer": answer}
    ]


def displayed(records):
    return [row["task_id"] for _, row, _, _, _ in
            sorted(records, key=lambda record: -record[0])[:MAX_HISTORY_ALTERNATIVES]]


def test_dual_lane_complementary_task_survives_shared_cap():
    query = "岑文澜的主要学术成就有哪些？"
    primary = [
        candidate("a", 64, "其他学者", "主要学术成就与研究"),
        candidate("b", 56, "另一学者", "主要学术成就介绍"),
        candidate("c", 48, "第三学者", "主要学术成就综述"),
        candidate("owner", 16, "岑文澜的研究", "古人群是主要方向。"),
    ]
    short = [candidate("owner", 4, "岑文澜的研究", "古人群是主要方向。"),
             *[candidate(row["task_id"], 2, row["task_id"], "主要学术")
               for _, row, *_ in primary[:3]]]
    assert "owner" not in displayed(primary)
    merged = merge_ownership_candidates(primary, short, query)
    assert "owner" in displayed(merged)
    assert len(displayed(merged)) == MAX_HISTORY_ALTERNATIVES


def test_duplicate_short_cues_do_not_displace_stronger_visible_tasks():
    query = "蓝纱桥的拱券结构有何特色？"
    primary = [candidate("a", 64, "结构分析", "蓝纱桥的拱券结构"),
               candidate("b", 56, "结构比较", "蓝纱桥的拱券结构"),
               candidate("c", 48, "工程报告", "蓝纱桥的拱券结构")]
    other = [candidate("duplicate", 4, "补充资料", "蓝纱桥的拱券结构")]
    assert displayed(merge_ownership_candidates(primary, other, query)) == ["a", "b", "c"]


def test_visible_short_winner_does_not_mask_a_novel_second_candidate():
    query = "蓝纱桥的拱券结构有何特色？"
    primary = [
        candidate("a", 64, "结构分析", "拱券结构有何特色"),
        candidate("b", 56, "工程研究", "拱券结构"),
        candidate("c", 48, "工程报告", "拱券结构"),
        candidate("owner", 16, "蓝纱桥", "桥面拱券"),
    ]
    short = [
        candidate("a", 7, "结构分析", "拱券结构有何特色"),
        candidate("owner", 3, "蓝纱桥", "桥面拱券"),
    ]
    # a is already visible and has more short-term overlap, but preserves
    # no specific object for the request.  The second lane result does.
    assert "owner" in displayed(merge_ownership_candidates(primary, short, query))


@pytest.mark.parametrize("terminal", ["completed", "failed"])
def test_malformed_legacy_nontext_does_not_break_shortlist(tmp_path, terminal):
    store = TaskStore(tmp_path)
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=45)
        add_turn(store, "owner", "蓝纱桥", "这是桥梁考察。", old)
        session = add_turn(store, "malformed", "另一次", "普通答复。", old)
        with store.db:
            if terminal == "completed":
                store.db.execute("""
                    UPDATE tasks SET session=json_set(session, '$.messages[1].content', 123)
                    WHERE task_id='malformed'
                """)
            else:
                store.db.execute("""
                    UPDATE task_turns SET deliverables_json='[{"text":123}]'
                    WHERE task_id='malformed'
                """)
        if terminal == "failed":
            add_turn(store, "malformed", "重试", "失败。", old, 2,
                     session=session, state=terminal)
        rows = store.recent_history_candidates(
            project=None, channel="cli", after=now - timedelta(days=30),
            evidence_terms=(("蓝纱桥",), ("蓝纱",)),
        )
        assert {row["task_id"] for row in rows} == {"owner"}
    finally:
        store.close()


def test_new_short_overlap_cannot_displace_more_distinct_visible_evidence():
    query = "蓝纱桥青垭坡结构特色"
    primary = [
        candidate("a", 64, "结构说明", "结构"),
        candidate("b", 56, "蓝纱桥", "桥梁"),
        candidate("c", 48, "青垭坡", "特点"),
    ]
    short = [candidate("partial", 2, "结构", "概述特色")]
    # Replacing c would discard two rare short cues about a different named
    # object in exchange for one rare short cue about a generic feature.
    assert displayed(merge_ownership_candidates(primary, short, query)) == ["a", "b", "c"]


@pytest.mark.parametrize("value", ['42', 'true', '{"metadata":"蓝纱桥"}', '["蓝纱桥"]'])
def test_invalid_json_content_is_not_eligible_as_assistant_prose(tmp_path, value):
    store = TaskStore(tmp_path)
    try:
        now = datetime.now(UTC)
        old = now - timedelta(days=45)
        add_turn(store, "malformed", "另一次", "普通答复。", old)
        with store.db:
            store.db.execute("""
                UPDATE tasks SET session=json_set(session, '$.messages[1].content',json(?))
                WHERE task_id='malformed'
            """, (value,))
        rows = store.recent_history_candidates(
            project=None, channel="cli", after=now - timedelta(days=30),
            evidence_terms=(("蓝纱桥",), ("蓝纱",)),
        )
        assert not rows
    finally:
        store.close()
