"""Discover public opportunities and recover local delivery through SQLite."""

import asyncio
import hashlib
import re
import sqlite3
import time
from datetime import UTC, date, datetime, timedelta
from datetime import time as wall_time
from types import SimpleNamespace
from urllib.parse import parse_qsl, urlencode, urlsplit

from dynamic_graph import ModelRequest
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.models.client import ModelCallError
from pydantic import BaseModel, Field, ValidationError

from ..message import messages
from . import prompts
from .store import MAX_ACTIVE_SUBSCRIPTIONS, DiscoveryStore


class SearchPlan(BaseModel):
    query: str = Field(max_length=128)
    memory_ids: list[str] = Field(max_length=8)
    topic: str = Field(default="", max_length=64)
    expires_on: date | None = None
    official_domain: str = Field(default="", max_length=253)


class DailyPlan(BaseModel):
    opportunities: list[SearchPlan] = Field(max_length=3)


class Opportunity(BaseModel):
    page: int = Field(ge=0)
    event_key: str = Field(default="", max_length=150)
    action_url: str = Field(default="", max_length=8192)
    expires_on: date | None = None
    expires_at: datetime | None = None
    quote: str = Field(min_length=12, max_length=300)
    finding: str = Field(min_length=1, max_length=180)
    reason: str = Field(min_length=1, max_length=140)
    memory_ids: list[str] = Field(min_length=1, max_length=8)


class Review(BaseModel):
    notification: Opportunity | None


class SubscriptionFinding(Opportunity):
    memory_ids: list[str] = Field(default_factory=list, max_length=0)
    published_on: date
    publication_quote: str = Field(min_length=8, max_length=120)


class SubscriptionReview(BaseModel):
    notification: SubscriptionFinding | None


_PUBLICATION_DATE = re.compile(
    r"(?<![0-9])([0-9]{4})(?:[-/.]|年)([0-9]{1,2})(?:[-/.]|月)([0-9]{1,2})(?:日)?(?![0-9])"
)


def _valid_publication(result, content, today):
    quote = result.publication_quote.strip()
    if not today - timedelta(days=2) <= result.published_on <= today or quote not in content:
        return False
    matches = _PUBLICATION_DATE.findall(quote)
    if len(matches) != 1:
        return False
    try:
        return date(*(int(part) for part in matches[0])) == result.published_on
    except ValueError:
        return False


class EntryReview(BaseModel):
    available: bool


class ProactiveDiscovery:
    def __init__(self, storage, model, search, fetch, observer, timezone, *, clock=None):
        self.storage, self.model, self.search, self.fetch = storage, model, search, fetch
        self.observer, self.timezone = observer, timezone
        self.clock = clock or (lambda: datetime.now(UTC))
        self._state = None

    @property
    def state(self):
        if self._state is None:
            self._state = DiscoveryStore(self.storage)
        return self._state

    def handle(self, text):
        parts = text.split(maxsplit=2)
        action = parts[1] if len(parts) > 1 else "status"
        value = parts[2].strip() if len(parts) > 2 else ""
        if action == "add" and value:
            topic, separator, criteria = value.partition("|")
            topic = " ".join(topic.split())
            criteria = criteria.strip() if separator else messages.PROACTIVE_SUB_DEFAULT
            if (not 1 <= len(topic) <= 64 or not 1 <= len(criteria) <= 180
                    or "|" in criteria or re.search(r"://|@|[\x00-\x1f\x7f]", value)):
                return messages.PROACTIVE_SUB_INVALID
            work_id = self.state.add_subscription(topic, criteria, self.clock().timestamp())
            if work_id is None:
                return messages.PROACTIVE_SUB_LIMIT.format(limit=MAX_ACTIVE_SUBSCRIPTIONS)
            return messages.PROACTIVE_SUB_ADDED.format(id=work_id, topic=topic, criteria=criteria)
        if action == "subscriptions" and not value:
            rows = self.state.subscriptions()
            return "\n".join(messages.PROACTIVE_SUB_ROW.format(
                id=row["id"], topic=row["topic"], criteria=row["criteria"],
                state=messages.PROACTIVE_SUB_ENABLED if row["enabled"] else messages.PROACTIVE_SUB_DISABLED,
            ) for row in rows) if rows else messages.PROACTIVE_SUB_EMPTY
        if action in {"enable", "disable"} and value:
            state = self.state.set_subscription_enabled(value, action == "enable", self.clock().timestamp())
            if state == "unknown":
                return messages.PROACTIVE_SUB_UNKNOWN
            if state == "limit":
                return messages.PROACTIVE_SUB_LIMIT.format(limit=MAX_ACTIVE_SUBSCRIPTIONS)
            return messages.PROACTIVE_SUB_CHANGED.format(
                id=value, state=messages.PROACTIVE_SUB_ENABLED if action == "enable"
                else messages.PROACTIVE_SUB_DISABLED,
            )
        settings = self.state.settings()
        if action in {"pause", "resume"} and not value:
            self.state.setting("paused", "1" if action == "pause" else None)
            return messages.PROACTIVE_PAUSED if action == "pause" else messages.PROACTIVE_RESUMED
        if action in {"mute", "unmute", "exclude", "include"} and 0 < len(value) <= 64:
            topic = action in {"mute", "unmute"}
            key = "mute:" + value.casefold() if topic else "exclude:" + value
            self.state.setting(key, value if action in {"mute", "exclude"} else None)
            return messages.PROACTIVE_SETTING_SAVED
        if action == "hours":
            if value == "all" or re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]-(?:[01][0-9]|2[0-3]):[0-5][0-9]", value):
                if value == "all" or value[:5] != value[6:]:
                    self.state.setting("hours", None if value == "all" else value)
                    return messages.PROACTIVE_SETTING_SAVED
        if action == "profile" and not value:
            profile = self.storage.proactive_profile(self.clock())
            return "\n".join(
                f"{key}  {fact['text']}" + (messages.PROACTIVE_EXCLUDED if "exclude:" + key in settings else "")
                for key, fact in profile.items()
            ) or messages.PROACTIVE_EMPTY
        if action == "why" and value:
            rows = self.state.recent(work_id=value)
            if rows and rows[0]["data"].get("reason"):
                data = rows[0]["data"]
                profile = self.storage.proactive_profile(self.clock())
                facts = [
                    profile[key]["text"] if key in profile and profile[key]["revision"] == revision else key
                    for key, revision in data["versions"].items()
                ]
                return "\n".join([data["reason"], data.get("source", ""), *facts]).strip()
            return messages.PROACTIVE_EMPTY
        if action == "status" and not value:
            heading = messages.PROACTIVE_STATUS.format(
                state=messages.PROACTIVE_PAUSED if "paused" in settings else messages.PROACTIVE_RESUMED,
                hours=settings.get("hours", messages.PROACTIVE_ALL_HOURS),
                topics=", ".join(v for k, v in settings.items() if k.startswith("mute:")) or "—",
            )
            rows = [
                f"{row['id']}  {row['data'].get('topic', '—')}  "
                f"{messages.PROACTIVE_STAGES[row['stage']]}"
                for row in self.state.recent()
            ]
            return "\n".join([heading, *rows, messages.PROACTIVE_USAGE])
        return messages.PROACTIVE_USAGE

    def _profile(self, now):
        settings = self.state.settings()
        return {key: item for key, item in self.storage.proactive_profile(now).items()
                if "exclude:" + key not in settings}

    async def run(self, notify, *, desktop=None):
        while True:
            await self.check(notify, desktop=desktop)
            await asyncio.sleep(30)

    def _end_of_day(self, day):
        return datetime.combine(day + timedelta(days=1), wall_time(), self.timezone).timestamp()

    def _muted(self, topic, settings):
        return bool(topic and "mute:" + topic.casefold() in settings)

    def _allowed(self, topic=""):
        settings = self.state.settings()
        return "paused" not in settings and not self._muted(topic, settings)

    def _work_allowed(self, work):
        data = work["data"]
        return self._allowed(data.get("topic", "")) and (
            not data.get("subscription_id") or self.state.active_subscription_work(work)
        )

    def _versions_match(self, data, profile):
        return all(key in profile and profile[key]["revision"] == revision
                   for key, revision in data.get("versions", {}).items())

    async def check(self, notify, *, desktop=None):
        profile = {}
        subscription_checked = False
        try:
            now = self.clock()
            today = now.astimezone(self.timezone)
            settings = self.state.settings()
            if "paused" in settings:
                return True
            profile = await asyncio.to_thread(self._profile, now)
            for _ in range(5):
                work = self.state.claim(
                    today.date().isoformat(), now.timestamp(), self._end_of_day(today.date()),
                    self._in_window(today, settings), bool(profile),
                )
                if work is None:
                    break
                subscription_checked = subscription_checked or bool(work["data"].get("subscription_id"))
                with self.observer.span("proactive.check") as outcome:
                    await self._advance(work, profile, now, notify, desktop, outcome)
        except (OSError, sqlite3.Error, ValidationError) as exc:
            self.observer.emit("proactive.failed", status="failed", data={"type": type(exc).__name__})
        return bool(profile) or subscription_checked

    def _in_window(self, local, settings):
        if "hours" not in settings:
            return True
        start, end = settings["hours"].split("-")
        current = local.strftime("%H:%M")
        return start <= current < end if start < end else current >= start or current < end

    async def _advance(self, work, profile, now, notify, desktop, outcome):
        stamp = now.timestamp()
        stage, data = work["stage"], work["data"]
        if not self._work_allowed(work):
            self.state.transition(work, "pending" if stage == "pending" else stage, stamp + 30)
            return
        if not self._versions_match(data, profile):
            self.state.transition(work, "stopped", stamp)
            return
        try:
            async with asyncio.timeout(90):
                if stage == "plan":
                    await self._plan(work, profile, now)
                elif stage == "search":
                    outcome["status"] = await self._discover(work, profile, now)
                else:
                    await self._deliver(work, notify, desktop)
        except asyncio.CancelledError:
            if stage != "pending":
                self.state.transition(work, stage, stamp)
            raise
        except (TimeoutError, ToolCallError, ModelCallError, ValidationError, OSError) as exc:
            if stage == "pending":
                self.state.transition(work, "uncertain", stamp)
            else:
                attempts = work["attempts"] + 1
                delay = 300 * 2 ** (attempts - 1)
                retryable = isinstance(exc, (TimeoutError, OSError, ValidationError)) or getattr(exc, "retryable", False)
                retry = retryable and attempts < 3 and stamp + delay < work["expires"]
                self.state.transition(work, stage if retry else "failed", stamp + delay, attempts=attempts)
            outcome.update(status="failed", error_type=type(exc).__name__)

    async def _deliver(self, work, notify, desktop):
        data = work["data"]
        now = self.clock()
        local = now.astimezone(self.timezone)
        if now.timestamp() >= work["expires"]:
            self.state.transition(work, "expired", now.timestamp())
            return
        settings = self.state.settings()
        if not self._work_allowed(work) or not self._in_window(local, settings):
            self.state.transition(work, "pending", now.timestamp() + 30)
            return
        text = data["notice"] + "\n" + messages.PROACTIVE_WHY.format(id=work["id"])
        day = local.date().isoformat()
        if not data.get("terminal_accepted"):
            if not self.state.reserve_terminal(work, day):
                self.state.transition(work, "pending", self._end_of_day(local.date()))
                return
            if notify(text) is False:
                self.state.release_terminal(work, day)
                self._retry_delivery(work, now)
                return
            data["terminal_accepted"] = now.timestamp()
            self.state.transition(work, "pending" if desktop else "accepted", now.timestamp(), data=data)
            return
        result = await desktop(text) if desktop else None
        if result is False:
            self._retry_delivery(work, now)
        else:
            data["desktop_result"] = "accepted" if result is True else "unavailable"
            self.state.transition(work, "accepted", now.timestamp())

    def _retry_delivery(self, work, now):
        attempts = work["attempts"] + 1
        retry_after = now.timestamp() + 300 * 2 ** (attempts - 1)
        retry = attempts < 3 and retry_after < work["expires"]
        self.state.transition(work, "pending" if retry else "failed", retry_after, attempts=attempts)

    async def _plan(self, work, profile, now):
        local = now.astimezone(self.timezone)
        settings = self.state.settings()
        batch = await self._model("proactive_plan", prompts.PLAN, {
            "now": local.isoformat(timespec="minutes"), "profile": profile,
            "muted_topics": sorted(key[5:] for key in settings if key.startswith("mute:")),
            "active_topics": sorted({
                item["topic"] for item in self.state.active_opportunities(now.timestamp())
                if self._versions_match(item, profile)
            }),
        }, DailyPlan)
        if "paused" in self.state.settings():
            self.state.transition(work, "plan", now.timestamp() + 30, attempts=work["attempts"])
            return
        opportunities = []
        topics = set()
        queries = set()
        for plan in batch.opportunities:
            query = plan.query.strip()
            topic = plan.topic.strip() or "公开信息"
            topic_key = topic.casefold()
            query_key = " ".join(query.casefold().split())
            if (not query or not plan.memory_ids or not set(plan.memory_ids) <= profile.keys()
                    or re.search(r"\b[\w.+-]+@[\w.-]+\.\w+|://|\d{9,}|[\x00-\x1f\x7f]", query)
                    or not self._allowed(topic) or topic_key in topics or query_key in queries):
                continue
            deadline = plan.expires_on or local.date()
            expires = self._end_of_day(min(deadline, local.date() + timedelta(days=6)))
            if expires <= now.timestamp():
                continue
            domain = plan.official_domain.lower().strip()
            if (not re.fullmatch(r"(?:[a-z0-9-]+\.)+[a-z]{2,}", domain)
                    or len(query) + len(domain) + 6 > 128):
                domain = ""
            topics.add(topic_key)
            queries.add(query_key)
            data = {
                "topic": topic, "topic_key": topic_key, "query": query, "domain": domain,
                "versions": {key: profile[key]["revision"] for key in sorted(plan.memory_ids)},
            }
            opportunities.append((data, expires))
        self.state.save_plan(work, now.timestamp(), opportunities)

    async def _model(self, role, instruction, data, schema):
        with self.observer.span("proactive.model", model_role=role) as outcome:
            try:
                response = await self.model.generate(ModelRequest(
                    role=role, system_instruction=prompts.SYSTEM, task_instruction=instruction,
                    input_data=data, output_schema=schema.model_json_schema(),
                    timeout_seconds=30, max_output_tokens=1280 if schema is DailyPlan else 768,
                ))
            except ModelCallError as exc:
                self.observer.emit("proactive.model_usage", status="failed", data={"usage": exc.usage})
                raise
            outcome["usage"] = response.usage
        return schema.model_validate(response.payload)

    async def _discover(self, work, profile, now):
        stamp = now.timestamp()
        local_time = now.astimezone(self.timezone).isoformat(timespec="minutes")
        data = work["data"]
        subscription = bool(data.get("subscription_id"))
        today = now.astimezone(self.timezone).date()
        query = data["query"]
        if subscription:
            query += f" after:{(today - timedelta(days=3)).isoformat()}"
        context = SimpleNamespace(deadline=time.monotonic() + 25)
        domain = data.get("domain", "")
        queries = [query]
        if domain and "site:" not in query:
            targeted = f"site:{domain} {query}"
            earliest = now.astimezone(self.timezone).date() - timedelta(days=45)
            recent = f"{targeted} after:{earliest.isoformat()}"
            queries.insert(0, recent if len(recent) <= 128 and "after:" not in query else targeted)
        urls = []
        for search_query in queries:
            if not self._work_allowed(work):
                self.state.transition(work, "search", stamp + 30)
                return "paused"
            results = await self.search({"query": search_query, "max_results": 3}, context)
            for item in results["results"]:
                url = item["url"]
                try:
                    parts = urlsplit(url)
                    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
                        continue
                    if len(url) > 8192 or any(char.isspace() or ord(char) < 32 for char in url):
                        continue
                    if domain and search_query != query and (
                        parts.hostname != domain and not parts.hostname.endswith("." + domain)
                    ):
                        continue
                    urls.append(parts._replace(fragment="").geturl())
                except ValueError:
                    continue
            if urls:
                break
        if not self._work_allowed(work):
            self.state.transition(work, "search", stamp + 30)
            return "paused"
        pages = await asyncio.gather(
            *(self.fetch({"url": url}, context) for url in dict.fromkeys(urls)),
            return_exceptions=True,
        )
        evidence = [{**page, "content": page["content"][:4000]} for page in pages if isinstance(page, dict)]
        if not evidence:
            if pages:
                raise next(error for error in pages if isinstance(error, BaseException))
            self._search_again(work, stamp)
            return "skipped"
        if not self._work_allowed(work):
            self.state.transition(work, "search", stamp + 30)
            return "paused"
        if subscription:
            review = await self._model("proactive_subscription_verify", prompts.SUBSCRIPTION_VERIFY, {
                "now": local_time, "topic": data["topic"], "criteria": data["criteria"], "pages": evidence,
            }, SubscriptionReview)
        else:
            review = await self._model("proactive_verify", prompts.VERIFY, {
                "now": local_time, "topic": data["topic"], "profile": profile, "pages": evidence,
            }, Review)
        if not self._work_allowed(work):
            self.state.transition(work, "search", stamp + 30)
            return "paused"
        result = review.notification
        if result is None or result.page >= len(evidence) or not set(result.memory_ids) <= profile.keys():
            self._search_again(work, stamp)
            return "skipped"
        source = evidence[result.page]
        if subscription and not _valid_publication(result, source["content"], today):
            self._search_again(work, stamp)
            return "skipped"
        if (result.quote.strip() not in source["content"] or len(result.quote.strip()) < 12
                or re.search(r"://|[\x00-\x1f\x7f]", result.finding + result.reason)):
            self.state.transition(work, "stopped", stamp)
            return "skipped"
        action_url = result.action_url or source["url"]
        if action_url != source["url"]:
            try:
                action = urlsplit(action_url)
                valid_action = (
                    action_url in source["content"] and action.scheme in {"http", "https"}
                    and action.hostname and action.username is None
                    and not any(char.isspace() or ord(char) < 32 for char in action_url)
                )
            except ValueError:
                valid_action = False
            if not valid_action:
                self.state.transition(work, "stopped", stamp)
                return "skipped"
            if not self._work_allowed(work):
                self.state.transition(work, "search", stamp + 30)
                return "paused"
            entry = await self.fetch({"url": action_url}, SimpleNamespace(deadline=time.monotonic() + 10))
            if not self._work_allowed(work):
                self.state.transition(work, "search", stamp + 30)
                return "paused"
            availability = await self._model("proactive_entry", prompts.ENTRY, {
                "now": local_time,
                "title": entry["title"],
                "content": entry["content"][:4000],
            }, EntryReview)
            if not availability.available:
                self._search_again(work, stamp)
                return "skipped"
        if not subscription:
            current = await asyncio.to_thread(self._profile, self.clock())
            if current != profile:
                self.state.transition(work, "stopped", stamp)
                return "skipped"
        expires = work["expires"]
        if result.expires_on:
            expires = min(expires, self._end_of_day(result.expires_on))
        if result.expires_at and result.expires_at.utcoffset() is not None:
            expires = min(expires, result.expires_at.timestamp())
        if expires <= self.clock().timestamp():
            self.state.transition(work, "expired", stamp)
            return "expired"
        url_key = hashlib.sha256(source["url"].encode()).hexdigest()
        keys = [url_key]
        parts = urlsplit(source["url"])
        canonical_query = urlencode(sorted(
            (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.casefold().startswith("utm_")
        ))
        canonical = parts._replace(scheme="https", query=canonical_query).geturl()
        keys.append(hashlib.sha256(canonical.encode()).hexdigest())
        if result.event_key:
            identity = "".join(char for char in result.event_key.casefold() if char.isalnum())
            if identity:
                keys.append(hashlib.sha256(("event:" + identity).encode()).hexdigest())
        data.update(
            versions={key: profile[key]["revision"] for key in sorted(set(data["versions"]) | set(result.memory_ids))},
            reason=result.reason,
            notice=messages.PROACTIVE_NOTICE.format(finding=result.finding, reason=result.reason, url=action_url),
            source=source["url"],
        )
        pending = self.state.transition(work, "pending", stamp, data=data, expires=expires, event_keys=keys)
        return "pending" if pending else "duplicate"

    def _search_again(self, work, stamp):
        if work["data"].get("subscription_id"):
            self.state.transition(work, "stopped", stamp)
            return
        due = stamp + 86400
        self.state.transition(work, "search" if due < work["expires"] else "stopped", due)
