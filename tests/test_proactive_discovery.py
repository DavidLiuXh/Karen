import asyncio
from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest
from dynamic_graph.models.client import ModelResponse
from test_schedule import Agent

from karen import IntentSession
from karen.context.contracts import Scope, SourceRef, StoredMemory
from karen.context.storage import Storage
from karen.observability import Observer
from karen.proactive.service import ProactiveDiscovery
from karen.task import TaskManager, console

NOW = datetime(2026, 12, 4, 4, tzinfo=UTC)
ZONE = ZoneInfo("Asia/Shanghai")
URL = "https://example.org/release"
EVIDENCE = "The city accessibility workshop includes an introductory Python track."


def fact(key, text, **changes):
    return StoredMemory(
        memory_id=key, layer="m1", text=text, fact_key=key, request_id="earlier",
        recorded_at=NOW - timedelta(days=14), created_at=NOW, updated_at=NOW,
        sources=[SourceRef(event_id="earlier", pointer="/text", source_role="user", occurred_at=NOW)],
        **changes,
    )


@pytest.fixture
def storage(tmp_path):
    store = Storage(tmp_path)
    store.initialize()
    store.commit_memories("earlier", [
        fact("location", "Lives in Beijing"),
        fact("preference", "Prefers short, free workshops"),
        fact("skill", "Uses Python"),
        fact("project-only", "An unrelated client project", scope=Scope(kind="project", project_id="a")),
        fact("old", "An outdated preference", state="superseded"),
    ], 0)
    return store


class Model:
    def __init__(self, evidence=EVIDENCE, *, review=True):
        self.calls = []
        self.evidence = evidence
        self.review = review

    async def generate(self, request):
        self.calls.append(request.role)
        profile = request.input_data["profile"]
        assert set(profile) == {"location", "preference", "skill"}
        if request.role == "proactive_plan":
            query = "Beijing accessibility short free " + profile["skill"]["text"].split()[-1]
            return ModelResponse({"opportunities": [{"query": query, "memory_ids": sorted(profile)}]})
        assert request.input_data["pages"][0]["url"] == URL
        return ModelResponse({"notification": {
            "page": 0, "quote": self.evidence, "finding": "报名参加本周的免费无障碍工作坊",
            "reason": "有一个简短的入门编程场次", "memory_ids": sorted(profile),
        } if self.review else None})


class Web:
    def __init__(self, on_fetch=None):
        self.queries = []
        self.on_fetch = on_fetch

    async def search(self, data, context):
        self.queries.append(data["query"])
        return {"results": [{"url": URL + "#info"}]}

    async def fetch(self, data, context):
        assert data["url"] == URL
        if self.on_fetch:
            self.on_fetch()
        return {"url": URL, "title": "City accessibility workshop", "content": EVIDENCE}


def discovery(storage, model, web, now=NOW):
    return ProactiveDiscovery(storage, model, web.search, web.fetch, Observer(), ZONE, clock=lambda: now)


async def test_console_delivers_from_existing_profile_without_any_input(storage, monkeypatch):
    notices = []
    desktop = []
    received = asyncio.Event()
    web = Web()
    model = Model()
    manager = TaskManager(Agent())

    async def notify(text, title):
        desktop.append((text, title))
        received.set()

    async def read_input():
        await asyncio.wait_for(received.wait(), 3)
        raise EOFError

    monkeypatch.setattr(console, "notify_desktop", notify)
    assert await console.run_console(
        manager, IntentSession(timezone=ZONE.key), read_input=read_input, display=notices.append,
        discovery=discovery(storage, model, web),
    ) == 0
    assert model.calls == ["proactive_plan", "proactive_verify"]
    assert web.queries == ["Beijing accessibility short free Python"]
    assert len(desktop) == 1 and desktop[0][0] in notices and URL in desktop[0][0]
    assert not manager.tasks

    storage.commit_memories("update", [fact("skill", "Uses JavaScript")], 1)
    reopened = Storage(storage.root)
    later = NOW + timedelta(days=1)
    await discovery(reopened, model, web).check(notices.append)
    assert len(model.calls) == 2
    await discovery(reopened, model, web, later).check(notices.append)
    assert web.queries[-1].endswith("JavaScript")
    assert sum(URL in notice for notice in notices) == 1


@pytest.mark.parametrize("reason", ["unsupported evidence", "no valuable finding", "memory changed"])
async def test_discovery_stays_silent(storage, reason):
    def update():
        storage.commit_memories("update", [fact("preference", "Avoid workshops")], 1)

    web = Web(on_fetch=update if reason == "memory changed" else None)
    model = Model(
        "A quote missing from the page" if reason == "unsupported evidence" else EVIDENCE,
        review=reason != "no valuable finding",
    )
    notices = []
    await discovery(storage, model, web).check(notices.append)
    assert web.queries and notices == []


async def test_empty_store_needs_no_model_or_web(tmp_path):
    store = Storage(tmp_path)
    store.initialize()
    model, web = Model(), Web()
    notices = []
    await discovery(store, model, web).check(notices.append)
    assert not model.calls and not web.queries and not notices


class DurableModel(Model):
    def __init__(self):
        super().__init__()
        self.page_url = URL

    async def generate(self, request):
        if request.role == "proactive_verify":
            self.page_url = request.input_data["pages"][0]["url"]
        original = request.input_data
        if request.role == "proactive_verify" and self.page_url != URL:
            from dataclasses import replace

            request = replace(request, input_data={
                **original, "pages": [{**original["pages"][0], "url": URL}],
            })
        response = await super().generate(request)
        if request.role == "proactive_plan":
            response.payload["opportunities"][0].update(topic="无障碍工作坊", expires_on="2026-12-09")
        elif response.payload["notification"]:
            response.payload["notification"].update(
                event_key="北京市｜无障碍工作坊｜2026-12-05", expires_at="2026-12-08T20:00:00+08:00",
            )
        return response


async def test_persisted_hours_pause_and_why(storage):
    web, model = Web(), DurableModel()
    notices = []
    service = discovery(storage, model, web)
    assert "已保存" in service.handle("/discover hours 13:00-18:00")
    await service.check(notices.append)
    assert service.state.recent()[0]["stage"] == "pending"
    assert not notices

    restarted = discovery(Storage(storage.root), model, web, NOW + timedelta(hours=2))
    assert "暂停" in restarted.handle("/discover pause")
    await restarted.check(notices.append)
    assert not notices and len(web.queries) == 1
    restarted.handle("/discover resume")
    await restarted.check(notices.append)
    assert len(notices) == 1 and len(web.queries) == 1
    assert "Uses Python" in restarted.handle("/discover why 2026-12-04")
    assert restarted.state.recent()[0]["stage"] == "accepted"


async def test_network_retry_and_concurrent_lease(storage):
    class FlakyWeb(Web):
        async def search(self, data, context):
            if not self.queries:
                self.queries.append(data["query"])
                raise OSError("simulated disconnect")
            await asyncio.sleep(0.01)
            return await super().search(data, context)

    web, model = FlakyWeb(), DurableModel()
    notices = []
    await discovery(storage, model, web).check(notices.append)
    assert len(web.queries) == 1 and not notices
    now = NOW + timedelta(minutes=6)
    services = [discovery(Storage(storage.root), model, web, now) for _ in range(2)]
    await asyncio.gather(*(service.check(notices.append) for service in services))
    assert len(notices) == 1 and len(web.queries) == 2
    assert model.calls.count("proactive_plan") == 1


async def test_uncertain_delivery_is_not_replayed(storage):
    web, model = Web(), DurableModel()
    attempted = []

    def delivered_then_failed(text):
        attempted.append(text)
        raise OSError("simulated ambiguous delivery")

    service = discovery(storage, model, web)
    await service.check(delivered_then_failed)
    assert service.state.recent()[0]["stage"] == "uncertain"
    await discovery(Storage(storage.root), model, web, NOW + timedelta(minutes=4)).check(attempted.append)
    assert len(attempted) == 1


async def test_known_delivery_rejection_retries_without_new_search(storage):
    web, model = Web(), DurableModel()
    service = discovery(storage, model, web)
    await service.check(lambda text: False)
    assert service.state.recent()[0]["stage"] == "pending"
    notices = []
    await discovery(storage, model, web, NOW + timedelta(minutes=6)).check(notices.append)
    assert len(notices) == 1 and len(web.queries) == 1


async def test_same_event_at_two_addresses_is_not_notified_twice(storage):
    class AlternateWeb(Web):
        url = URL

        async def search(self, data, context):
            self.queries.append(data["query"])
            return {"results": [{"url": self.url}]}

        async def fetch(self, data, context):
            return {"url": self.url, "title": "City accessibility workshop", "content": EVIDENCE}

    web, model = AlternateWeb(), DurableModel()
    notices = []
    await discovery(storage, model, web).check(notices.append)
    web.url = "https://events.example.org/other-location"
    await discovery(storage, model, web, NOW + timedelta(days=1)).check(notices.append)
    assert len(notices) == 1 and len(web.queries) == 2


async def test_expired_pending_and_muted_search_stay_silent(storage):
    web, model = Web(), DurableModel()
    notices = []
    service = discovery(storage, model, web)
    service.handle("/discover mute 无障碍工作坊")
    await service.check(notices.append)
    assert not web.queries
    next_day = NOW + timedelta(days=1)
    service.handle("/discover unmute 无障碍工作坊")
    service.handle("/discover hours 13:00-17:00")
    await discovery(storage, model, web, next_day).check(notices.append)
    assert service.state.recent()[0]["stage"] == "pending"
    after_expiry = NOW + timedelta(days=5, hours=2)
    await discovery(storage, model, web, after_expiry).check(notices.append)
    assert not notices
    assert service.state.recent(work_id="2026-12-05")[0]["stage"] == "expired"


def test_old_skill_keeps_a_slot_when_profile_has_many_newer_facts(storage):
    store = storage
    store.commit_memories("newer", [fact(f"preference.{i}", f"Preference {i}") for i in range(30)], 1)
    profile = store.proactive_profile(NOW)
    assert len(profile) == 20 and "skill" in profile and "location" in profile


async def test_desktop_retry_preserves_terminal_acceptance(storage):
    web, model = Web(), DurableModel()
    terminal, desktop_receipts = [], []

    async def desktop(text):
        desktop_receipts.append(text)
        return len(desktop_receipts) == 2

    await discovery(storage, model, web).check(terminal.append, desktop=desktop)
    reopened = discovery(Storage(storage.root), model, web, NOW + timedelta(minutes=6))
    await reopened.check(terminal.append, desktop=desktop)
    assert len(terminal) == 1 and len(desktop_receipts) == 2
    assert reopened.state.recent()[0]["data"]["desktop_result"] == "accepted"


async def test_process_loss_after_delivery_claim_is_uncertain(storage):
    web, model = Web(), DurableModel()
    service = discovery(storage, model, web)
    service.handle("/discover hours 13:00-18:00")
    notices = []
    await service.check(notices.append)
    later = NOW + timedelta(hours=2)
    claimed = service.state.claim("2026-12-04", later.timestamp(), later.timestamp() + 3600, True, True)
    assert claimed["stage"] == "pending"
    restarted = discovery(Storage(storage.root), model, web, later + timedelta(minutes=3))
    await restarted.check(notices.append)
    assert not notices and restarted.state.recent()[0]["stage"] == "uncertain"


async def test_exclusion_is_persisted_and_keeps_fact_out_of_model(storage):
    class InspectModel:
        async def generate(self, request):
            assert "skill" not in request.input_data["profile"]
            assert "preference" in request.input_data["profile"]
            return ModelResponse({"opportunities": []})

    web = Web()
    service = discovery(storage, InspectModel(), web)
    service.handle("/discover exclude skill")
    restarted = discovery(Storage(storage.root), InspectModel(), web)
    await restarted.check(lambda text: pytest.fail(text))
    assert not web.queries
    assert "skill  Uses Python（已排除）" in restarted.handle("/discover profile")


async def test_linked_entry_with_unavailable_content_does_not_trigger_notice(storage):
    action_url = "https://example.org/enroll"

    class EntryModel(DurableModel):
        async def generate(self, request):
            if request.role == "proactive_entry":
                assert "profile" not in request.input_data
                assert "expired" in request.input_data["content"]
                self.calls.append(request.role)
                return ModelResponse({"available": False})
            response = await super().generate(request)
            if request.role == "proactive_verify":
                response.payload["notification"]["action_url"] = action_url
            return response

    class EntryWeb(Web):
        async def fetch(self, data, context):
            if data["url"] == action_url:
                return {"url": action_url, "title": "Enrollment closed", "content": "This entry has expired."}
            page = await super().fetch(data, context)
            page["content"] += f" Apply at {action_url}"
            return page

    model, web = EntryModel(), EntryWeb()
    notices = []
    await discovery(storage, model, web).check(notices.append)
    assert "proactive_entry" in model.calls
    assert not notices


async def test_pause_during_search_prevents_fetch_and_resumes_after_restart(storage):
    started, release = asyncio.Event(), asyncio.Event()

    class BlockingWeb(Web):
        async def search(self, data, context):
            started.set()
            await release.wait()
            return await super().search(data, context)

        async def fetch(self, data, context):
            assert "paused" not in service.state.settings()
            return await super().fetch(data, context)

    model, web = DurableModel(), BlockingWeb()
    notices = []
    service = discovery(storage, model, web)
    running = asyncio.create_task(service.check(notices.append))
    await asyncio.wait_for(started.wait(), 2)
    service.handle("/discover pause")
    release.set()
    await running
    assert not notices and model.calls == ["proactive_plan"]
    reopened = discovery(Storage(storage.root), model, web, NOW + timedelta(minutes=1))
    reopened.handle("/discover resume")
    await reopened.check(notices.append)
    assert len(notices) == 1 and model.calls == ["proactive_plan", "proactive_verify"]


async def test_known_official_source_gets_bounded_recent_search_first(storage):
    class OfficialModel(DurableModel):
        async def generate(self, request):
            response = await super().generate(request)
            if request.role == "proactive_plan":
                response.payload["opportunities"][0]["official_domain"] = "example.org"
            return response

    model, web = OfficialModel(), Web()
    notices = []
    await discovery(storage, model, web).check(notices.append)
    assert web.queries == ["site:example.org Beijing accessibility short free Python after:2026-10-20"]
    assert len(notices) == 1


async def test_ambiguous_desktop_timeout_does_not_retry(storage):
    web, model = Web(), DurableModel()
    terminal, desktop_receipts = [], []

    async def desktop(text):
        desktop_receipts.append(text)
        raise TimeoutError("desktop may have received it")

    await discovery(storage, model, web).check(terminal.append, desktop=desktop)
    reopened = discovery(Storage(storage.root), model, web, NOW + timedelta(minutes=6))
    await reopened.check(terminal.append, desktop=desktop)
    assert len(terminal) == len(desktop_receipts) == 1
    assert reopened.state.recent()[0]["stage"] == "uncertain"


async def test_plans_distinct_professional_and_personal_interests_in_one_call(storage):
    storage.commit_memories("earlier", [fact("tea", "Enjoys drinking tea")], 1)

    class MultipleInterests:
        calls = []

        async def generate(self, request):
            self.calls.append(request.role)
            if request.role == "proactive_plan":
                return ModelResponse({"opportunities": [
                    {"topic": "编程活动", "query": "Beijing Python workshop", "memory_ids": ["location", "skill"]},
                    {"topic": "茶业展会", "query": "Beijing tea trade fair", "memory_ids": ["location", "tea"]},
                ]})
            return ModelResponse({"notification": None})

    class SearchWithoutResults(Web):
        async def search(self, data, context):
            self.queries.append(data["query"])
            return {"results": []}

    model, web = MultipleInterests(), SearchWithoutResults()
    service = discovery(storage, model, web)
    await service.check(lambda text: pytest.fail(text))
    assert model.calls == ["proactive_plan"]
    assert set(web.queries) == {"Beijing Python workshop", "Beijing tea trade fair"}
    assert {row["data"]["topic"] for row in service.state.recent()} == {"编程活动", "茶业展会"}


def test_daily_delivery_limit_preserves_existing_reservation(storage):
    with storage.connection() as db:
        db.execute("CREATE TABLE discovery_delivery_days(day TEXT PRIMARY KEY, work_id TEXT NOT NULL)")
        db.execute("INSERT INTO discovery_delivery_days VALUES ('2026-12-04', 'previous')")
    state = discovery(storage, Model(), Web()).state
    day = "2026-12-04"
    stamp = NOW.timestamp()
    with storage.connection() as db:
        db.executemany(
            "INSERT INTO discovery_work(id,stage,due,expires,lease) VALUES (?,'sending',?,?,'test')",
            [(f"new-{index}", stamp, stamp + 3600) for index in range(3)],
        )
    deliveries = [{"id": f"new-{index}", "lease": "test"} for index in range(3)]
    assert [state.reserve_terminal(work, day) for work in deliveries] == [True, True, False]
    assert state.reserve_terminal(deliveries[-1], "2026-12-05")
