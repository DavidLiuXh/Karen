"""Explicit subscriptions share Discover's verified and deduplicated delivery."""

import asyncio
from datetime import timedelta

import pytest
from dynamic_graph.models.client import ModelResponse
from test_proactive_discovery import NOW, URL, ZONE, discovery
from test_schedule import Agent

from karen import IntentSession
from karen.context.storage import Storage
from karen.proactive.store import SUBSCRIPTION_INTERVAL
from karen.task import TaskManager, console

TOPIC = "考古"
CRITERIA = "仅重大考古发现，不发日报"
PAGE_DATE = "2026年12月4日"
EVIDENCE = "考古研究机构公布一处此前未见的完整遗址。"


@pytest.fixture
def empty_store(tmp_path):
    storage = Storage(tmp_path)
    storage.initialize()
    return storage


class Web:
    def __init__(self):
        self.queries = []
        self.fetched = []

    async def search(self, data, context):
        self.queries.append(data["query"])
        return {"results": [{"url": URL + "#article"}]}

    async def fetch(self, data, context):
        self.fetched.append(data["url"])
        return {"url": URL, "title": "考古研究机构发布", "content": PAGE_DATE + "\n" + EVIDENCE}


class Model:
    def __init__(self, *, mode="match", during_review=lambda: None):
        self.mode = mode
        self.calls = []
        self.during_review = during_review

    async def generate(self, request):
        self.calls.append(request.role)
        assert request.role == "proactive_subscription_verify"
        assert request.input_data["topic"] == TOPIC
        assert request.input_data["criteria"] == CRITERIA
        assert "profile" not in request.input_data
        self.during_review()
        finding = {
            "page": 0, "quote": EVIDENCE, "published_on": "2026-12-04",
            "publication_quote": PAGE_DATE, "event_key": "2026 new site",
            "finding": EVIDENCE, "reason": "研究机构确认新的重要遗址。",
        }
        if self.mode == "old":
            finding["published_on"] = "2026-11-20"
        if self.mode == "invented-date":
            finding["publication_quote"] = "2026-12-04 新近发布"
        if self.mode == "wrong-date":
            finding["published_on"] = "2026-12-03"
        if self.mode == "wrong-evidence":
            finding["quote"] = "这个引用并未出现在发布机构的正文中。"
        return ModelResponse({"notification": finding if self.mode != "irrelevant" else None})


def _add(service):
    reply = service.handle(f"/discover add {TOPIC} | {CRITERIA}")
    assert "已保存关注" in reply
    rows = service.state.subscriptions()
    assert len(rows) == 1 and rows[0]["topic"] == TOPIC
    return rows[0]["id"]


async def test_console_add_works_without_memory_or_general_planner(empty_store):
    web, model = Web(), Model()
    service = discovery(empty_store, model, web)
    delivered = asyncio.Event()
    terminal, desktop = [], []
    inputs = iter((f"/discover add {TOPIC} | {CRITERIA}", "/discover subscriptions"))

    async def read_input():
        try:
            return next(inputs)
        except StopIteration:
            await asyncio.wait_for(delivered.wait(), 35)
            raise EOFError from None

    async def notify(text, title):
        desktop.append(text)
        delivered.set()
        return True

    # Drive the normal check loop after the actual console saves the command.
    async def run(notice, *, desktop):
        while True:
            if await service.check(notice, desktop=desktop):
                return await asyncio.sleep(60)
            await asyncio.sleep(0.01)

    manager = TaskManager(Agent())
    service.run = run
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(console, "notify_desktop", notify)
    try:
        assert await console.run_console(
            manager, IntentSession(timezone=ZONE.key), read_input=read_input, display=terminal.append,
            discovery=service,
        ) == 0
    finally:
        monkeypatch.undo()
    assert any("已保存关注" in notice for notice in terminal)
    assert any("[启用]" in notice and TOPIC in notice for notice in terminal)
    assert len(desktop) == 1
    assert URL in desktop[0] and desktop[0] in terminal
    assert web.queries == ["考古 after:2026-12-01"]
    assert model.calls == ["proactive_subscription_verify"]
    assert not manager.tasks


async def test_persists_and_rechecks_without_duplicates_or_extra_daily_plan(empty_store):
    web, model, notices = Web(), Model(), []
    first = discovery(empty_store, model, web)
    work_id = _add(first)
    assert _add(first) == work_id
    await first.check(notices.append)
    reopened = Storage(empty_store.root)
    early = discovery(reopened, model, web, NOW + timedelta(seconds=SUBSCRIPTION_INTERVAL-1))
    await early.check(notices.append)
    assert len(web.queries) == len(notices) == 1
    later = discovery(reopened, model, web, NOW + timedelta(seconds=SUBSCRIPTION_INTERVAL))
    await later.check(notices.append)
    assert len(web.queries) == 2 and len(notices) == 1
    assert later.state.subscriptions()[0]["id"] == work_id


@pytest.mark.parametrize("mode", ["irrelevant", "old", "invented-date", "wrong-date", "wrong-evidence"])
async def test_no_notification_without_current_matching_verified_evidence(empty_store, mode):
    web, model, notices = Web(), Model(mode=mode), []
    service = discovery(empty_store, model, web)
    _add(service)
    await service.check(notices.append)
    assert len(web.fetched) == 1 and not notices


async def test_disable_during_review_prevents_pending_delivery(empty_store):
    web, notices = Web(), []
    service = discovery(empty_store, None, web)
    work_id = _add(service)
    service.model = Model(during_review=lambda: service.handle(f"/discover disable {work_id}"))
    await service.check(notices.append)
    assert not notices and "[停用]" in service.handle("/discover subscriptions")
    later = discovery(empty_store, Model(), web, NOW + timedelta(days=1))
    await later.check(notices.append)
    assert len(web.queries) == 1
    assert "启用" in later.handle(f"/discover enable {work_id}")
    assert later.state.subscriptions()[0]["enabled"] == 1


def test_commands_limit_and_validate_and_do_not_require_network(empty_store):
    web = Web()
    service = discovery(empty_store, Model(), web)
    assert len(service.handle("/discover help").splitlines()) == 5
    assert "用法" in service.handle("/discover add https://example.org | 任意")
    assert "未找到" in service.handle("/discover disable unknown")
    for n in range(5):
        assert "已保存关注" in service.handle(f"/discover add 主题 {n}")
    assert "最多" in service.handle("/discover add 另一项")
    assert len(service.handle('/discover subscriptions').splitlines()) == 5
    assert len(service.state.subscriptions()) == 5 and not web.queries
