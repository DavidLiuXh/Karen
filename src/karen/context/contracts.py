"""Public memory contracts and the structured model responses they validate."""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator
from pydantic_core import PydanticCustomError

from . import prompts as prompt_text


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def checked_zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError:
        raise ValueError("timezone must be a valid IANA timezone") from None


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TimeRange(Contract):
    start: datetime
    end: datetime

    @model_validator(mode="after")
    def valid_range(self):
        if self.start.tzinfo is None or self.end.tzinfo is None or self.start >= self.end:
            raise ValueError("time range must contain ordered, timezone-aware instants")
        return self


class ContextEvent(Contract):
    schema_version: Literal[1] = 1
    event_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1)
    conversation_id: str = Field(min_length=1)
    request_id: str = Field(min_length=1)
    event_type: Literal["user_message", "assistant_message", "goal_created", "task_result"]
    occurred_at: datetime = Field(default_factory=utcnow)
    timezone: str
    project_id: str | None = None
    redacted_fields: list[str] = Field(default_factory=list)
    payload: dict[str, JsonValue]

    @model_validator(mode="after")
    def valid_clock(self):
        checked_zone(self.timezone)
        if self.occurred_at.tzinfo is None:
            raise ValueError("occurred_at must be timezone-aware")
        return self


class WriteReceipt(Contract):
    event_id: str
    sequence: int


class WriteStatus(Contract):
    receipt: WriteReceipt
    raw: Literal["queued", "persisted", "failed"] = "queued"
    derived: Literal["pending", "held", "extracting", "committed", "skipped", "failed"] = "pending"
    index: Literal["pending", "indexed", "partial", "failed"] = "pending"
    attempts: int = 0
    error_code: str | None = None


class MemoryError(Exception):
    """Only safe codes escape the storage/model boundary."""


class MemoryQueueFull(MemoryError):
    pass


class PersistenceError(MemoryError):
    pass


class MemoryFlushError(MemoryError):
    def __init__(self, statuses: list[WriteStatus]):
        self.statuses = statuses
        super().__init__("MEMORY_FLUSH_INCOMPLETE")


class SourceRef(Contract):
    event_id: str
    pointer: str
    quote: str | None = ""
    source_role: Literal["user", "assistant", "tool"]
    occurred_at: datetime
    sequence: int | None = None
    relative_file: str | None = None
    storage_state: Literal["queued", "persisted", "failed"] = "persisted"


class Evidence(Contract):
    event_id: str
    pointer: str
    quote: str | None = Field(min_length=1)


class Scope(Contract):
    kind: Literal["global", "project"] = "global"
    project_id: str | None = None

    @model_validator(mode="after")
    def valid_scope(self):
        if (self.kind == "project") != bool(self.project_id):
            raise ValueError("project scope requires project_id; global scope forbids it")
        return self


class TemporalValue(Contract):
    value: str
    precision: Literal["instant", "day", "month"]
    timezone: str
    origin: Literal["explicit", "inferred"] = "explicit"

    @model_validator(mode="after")
    def valid_value(self):
        checked_zone(self.timezone)
        fmt = {"day": "%Y-%m-%d", "month": "%Y-%m"}
        if self.precision == "instant":
            if datetime.fromisoformat(self.value).tzinfo is None:
                raise ValueError("instant requires an offset")
        else:
            pattern = (
                r"[0-9]{4}-[0-9]{2}-[0-9]{2}" if self.precision == "day" else r"[0-9]{4}-[0-9]{2}"
            )
            if not re.fullmatch(pattern, self.value):
                raise ValueError("date must use canonical ISO precision")
            datetime.strptime(self.value, fmt[self.precision])
        return self

    def bounds(self) -> tuple[datetime, datetime]:
        if self.precision == "instant":
            instant = datetime.fromisoformat(self.value)
            return instant, instant
        start = datetime.fromisoformat(self.value + ("-01" if self.precision == "month" else ""))
        start = start.replace(tzinfo=ZoneInfo(self.timezone))
        if self.precision == "day":
            end = start + timedelta(days=1)
        else:
            end = (
                start.replace(year=start.year + 1, month=1)
                if start.month == 12
                else start.replace(month=start.month + 1)
            )
        return start, end


class FactCandidate(Contract):
    candidate_id: str
    subject: str = "user"
    fact_key: str = Field(min_length=1)
    value: JsonValue
    text: str = Field(min_length=1)
    scope: Scope = Field(default_factory=Scope)
    evidence: list[Evidence] = Field(min_length=1)
    inferred_preference: bool = False
    valid_from: TemporalValue | None = None
    valid_to: TemporalValue | None = None

    @model_validator(mode="after")
    def valid_period(self):
        if (
            self.valid_from
            and self.valid_to
            and self.valid_from.bounds()[0] > self.valid_to.bounds()[1]
        ):
            raise ValueError("INVALID_FACT_PERIOD")
        return self


ACTION_STATUSES = frozenset(
    {"requested", "planned", "attempted", "completed", "failed", "cancelled"}
)


class SummaryDraft(Contract):
    text: str = Field(min_length=1)
    event_kind: str
    actions: list[dict[str, JsonValue]] = Field(default_factory=list)
    facts: list[dict[str, JsonValue]] = Field(default_factory=list)
    outcome: dict[str, JsonValue] = Field(default_factory=dict)
    artifact_refs: list[dict[str, JsonValue]] = Field(default_factory=list)
    evidence: list[Evidence] = Field(min_length=1)

    @model_validator(mode="after")
    def valid_action_states(self):
        if any(
            action.get("status") is not None
            and (not isinstance(action["status"], str) or action["status"] not in ACTION_STATUSES)
            for action in self.actions
        ):
            raise PydanticCustomError("invalid_action_status", "INVALID_ACTION_STATUS")
        return self


class Extraction(Contract):
    facts: list[FactCandidate] = Field(default_factory=list)
    summaries: list[SummaryDraft] = Field(default_factory=list)


class EventExtraction(Extraction):
    event_id: str


class BatchExtraction(Contract):
    events: list[EventExtraction]


class FactDecision(Contract):
    candidate_id: str
    verification: Literal["supported", "uncertain", "rejected"]
    operation: Literal["new", "coexist", "reinforce", "replace", "correct", "conflict", "ignore"]
    matched_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)
    canonical_value: JsonValue = None
    supporting_choices: list[Evidence] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_normalization(self):
        if self.canonical_value is not None and self.operation != "reinforce":
            raise ValueError("CANONICAL_VALUE_ONLY_FOR_REINFORCEMENT")
        return self


class Verification(Contract):
    decisions: list[FactDecision]


class StoredMemory(Contract):
    memory_id: str
    layer: Literal["m1", "m2"]
    text: str
    subject: str = "user"
    fact_key: str = ""
    value: JsonValue = None
    scope: Scope = Field(default_factory=Scope)
    sources: list[SourceRef]
    state: Literal["active", "superseded", "corrected", "conflicted"] = "active"
    verification_state: Literal["supported", "uncertain", "rejected"] = "supported"
    verification_reason: str = ""
    assertion_type: Literal["explicit", "observed", "inferred"] = "explicit"
    recorded_at: datetime
    created_at: datetime
    updated_at: datetime
    valid_from: TemporalValue | None = None
    valid_to: TemporalValue | None = None
    supersedes: list[str] = Field(default_factory=list)
    corrects: list[str] = Field(default_factory=list)
    conflict_group_id: str | None = None
    related_memory_ids: list[str] = Field(default_factory=list)
    request_id: str
    event_kind: str = ""
    actions: list[dict[str, JsonValue]] = Field(default_factory=list)
    facts: list[dict[str, JsonValue]] = Field(default_factory=list)
    outcome: dict[str, JsonValue] = Field(default_factory=dict)
    artifact_refs: list[dict[str, JsonValue]] = Field(default_factory=list)
    extractor_model: str | None = None
    verifier_model: str | None = None
    prompt_version: str = "1"
    revision: int = 0

    def anchor_source(self) -> SourceRef | None:
        """m2 evidence is validated through its new event, so the last sequence is its anchor."""
        return max(self.sources, key=lambda s: (s.sequence or 0, s.occurred_at), default=None)

    def evidence_context(self) -> list[dict[str, JsonValue]]:
        anchor = self.anchor_source()
        if anchor is None:
            return []
        users = sorted(
            (s for s in self.sources if s.source_role == "user" and s != anchor),
            key=lambda s: (s.sequence or 0, s.occurred_at), reverse=True,
        )
        selected = [anchor, *users[:2]]
        data = []
        for source in selected:
            item = source.model_dump(mode="json")
            limit = 800 if source == anchor else 400
            if source.quote is not None:
                quote = source.quote.encode()[:limit].decode("utf-8", errors="ignore")
                item["quote"] = quote
                item["quote_truncated"] = quote != source.quote
            data.append(item)
        return data

    def context(self) -> dict[str, JsonValue]:
        """Keep evidence and temporal semantics; leave processing diagnostics in the store."""
        data = self.model_dump(
            mode="json",
            exclude={
                "verification_reason",
                "created_at",
                "updated_at",
                "extractor_model",
                "verifier_model",
                "prompt_version",
                "revision",
                "actions",
                "outcome",
                "artifact_refs",
            },
        )
        data["sources"] = self.evidence_context()
        data["sources_complete"] = len(data["sources"]) == len(self.sources)
        if self.layer == "m2":
            text = self.text.encode()[:1200].decode("utf-8", errors="ignore")
            data["text"] = text
            data["text_truncated"] = text != self.text
        return data

    def ranking_context(self) -> dict[str, JsonValue]:
        """Rank semantic summaries with provenance and temporal/version boundaries."""
        data = {key: value for key, value in self.context().items() if key in {
                "memory_id",
                "layer",
                "text",
                "subject",
                "fact_key",
                "value",
                "scope",
                "state",
                "verification_state",
                "assertion_type",
                "recorded_at",
                "valid_from",
                "valid_to",
                "supersedes",
                "corrects",
                "conflict_group_id",
                "related_memory_ids",
                "request_id",
                "event_kind",
                "sources", "sources_complete", "text_truncated",
            }}
        return data


class RecallQuery(Contract):
    text: str = Field(min_length=1)
    timezone: str
    current_time_utc: datetime = Field(default_factory=utcnow)
    conversation_id: str
    request_id: str
    exclude_event_ids: list[str] = Field(default_factory=list)
    time_constraint: TimeRange | None = None
    project_id: str | None = None
    current_task_messages: list[dict[str, JsonValue]] = Field(default_factory=list)
    bound_delivery: dict[str, JsonValue] | None = None
    discussion_review: bool = False

    @model_validator(mode="after")
    def valid_clock(self):
        checked_zone(self.timezone)
        if self.current_time_utc.tzinfo is None:
            raise ValueError("current_time_utc must be timezone-aware")
        return self


class QueryAnalysis(Contract):
    recall_needed: bool = Field(default=True, description=prompt_text.QUERY_RECALL_NEEDED_DESCRIPTION)
    recall_reason: str = Field(default="", description=prompt_text.QUERY_RECALL_REASON_DESCRIPTION)
    search_text: str = Field(min_length=1)
    kind: Literal["relevance", "facts", "detail", "collection"] = Field(
        default="relevance",
        description=(
            prompt_text.QUERY_ANALYSIS_KIND_DESCRIPTION
        ),
    )
    detail_view: Literal["conversation", "raw"] = Field(
        default="conversation", description="For implicit task expansion: conversation evidence by default; raw only when the user needs prior execution internals, schemas, tool metadata, or logs.",
    )
    dialogue_dependency: Literal["none", "current_task", "needed", "uncertain"] = Field(
        default="none",
        description=(
            prompt_text.QUERY_ANALYSIS_DIALOGUE_DEPENDENCY_DESCRIPTION
        ),
    )
    requires_task_selection: bool = Field(
        default=False,
        description=(
            prompt_text.QUERY_ANALYSIS_REQUIRES_TASK_SELECTION_DESCRIPTION
        ),
    )
    time_mode: Literal["current", "effective_at", "known_at", "timeline", "unspecified"] = Field(
        default="current",
        description=(
            prompt_text.QUERY_ANALYSIS_TIME_MODE_DESCRIPTION
        ),
    )
    at: datetime | None = Field(
        default=None,
        description=prompt_text.QUERY_ANALYSIS_AT_DESCRIPTION,
    )
    time_range: TimeRange | None = Field(
        default=None,
        description=(
            prompt_text.QUERY_ANALYSIS_TIME_RANGE_DESCRIPTION
        ),
    )
    entities: list[str] = Field(default_factory=list)
    needed_fact_keys: list[str] = Field(default_factory=list)
    collection_target: Literal["tasks", "interactions"] = Field(
        default="interactions",
        description=(
            prompt_text.QUERY_ANALYSIS_COLLECTION_TARGET_DESCRIPTION
        ),
    )
    task_status: Literal["COMPLETED", "FAILED", "CANCELLED"] | None = None

    @model_validator(mode="after")
    def validate_scope_and_time(self):
        if not self.recall_needed and (
            self.kind != "relevance" or self.uses_external_history or self.needed_fact_keys
            or self.requires_task_selection or self.time_range is not None
            or self.time_mode in {"effective_at", "known_at", "timeline"}
        ):
            raise PydanticCustomError(
                "recall_scope_conflict", "Skipping recall conflicts with required memory scope",
            )
        if self.requires_task_selection and not self.uses_external_history:
            raise PydanticCustomError(
                "external_task_required", "Task selection requires external history",
            )
        if self.at is not None and self.at.tzinfo is None:
            raise PydanticCustomError("at_timezone_required", "at must be timezone-aware")
        if self.time_mode in {"effective_at", "known_at"} and self.at is None:
            raise PydanticCustomError(
                "time_reference_required",
                "time_mode={time_mode} requires an explicit timezone-aware at",
                {"time_mode": self.time_mode},
            )
        return self

    @property
    def uses_external_history(self) -> bool:
        return self.dialogue_dependency in {"needed", "uncertain"}


class RankedCandidate(Contract):
    memory_id: str
    relevance: Literal["relevant", "uncertain", "irrelevant"]
    reason: str = Field(default="", description=prompt_text.RANKED_CANDIDATE_REASON_DESCRIPTION)


class Ranking(Contract):
    ranking: list[RankedCandidate]
    history_status: Literal["none", "selected", "ambiguous", "unavailable"] = "none"
    related_request_ids: list[str] = Field(default_factory=list)
    selected_event_ids: list[str] = Field(default_factory=list)
    history_reason: str = Field(default="", max_length=500)


class MemoryHit(Contract):
    memory: StoredMemory
    relevance: Literal["relevant", "uncertain", "unverified"]
    fusion_rank: int
    rerank_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    evidence_only: bool = False

    def context(self) -> dict[str, JsonValue]:
        """Evidence for reasoning; ranking diagnostics remain on the recall result."""
        return {
            "memory": self.memory.context(),
            "relevance": self.relevance,
            "evidence_only": self.evidence_only,
        }


class DetailQuery(Contract):
    text: str
    view: Literal["conversation", "raw"] = "raw"
    sources: list[SourceRef] = Field(default_factory=list)
    exclude_event_ids: list[str] = Field(default_factory=list)
    request_id: str | None = None
    conversation_id: str | None = None
    time_range: TimeRange | None = None


class DetailHit(Contract):
    text: str
    source: SourceRef
    request_id: str
    truncated: bool = False

    def context(self) -> dict[str, JsonValue]:
        """Keep provenance without repeating a quote already present in the text."""
        data = self.model_dump(mode="json")
        if self.source.quote and self.source.quote in self.text:
            data["source"].pop("quote")
        return data


class DetailSearchResult(Contract):
    status: Literal["complete", "partial", "needs_scope", "unavailable"]
    hits: list[DetailHit] = Field(default_factory=list)
    scanned_events: int = 0
    scope: dict[str, JsonValue] = Field(default_factory=dict)


class History(Contract):
    status: Literal["none", "selected", "ambiguous", "unavailable"] = "none"
    reason: str = ""
    messages: list[dict[str, JsonValue]] = Field(default_factory=list)
    complete: bool = True


class RecallResult(Contract):
    status: Literal["ok", "empty", "degraded", "unavailable"]
    m1: list[MemoryHit] = Field(default_factory=list)
    m2: list[MemoryHit] = Field(default_factory=list)
    details: list[DetailHit] = Field(default_factory=list)
    related_request_ids: list[str] = Field(default_factory=list)
    history: History = Field(default_factory=History)
    snapshot_revision: int = 0
    query_time_basis: dict[str, JsonValue] = Field(default_factory=dict)
    degradations: list[str] = Field(default_factory=list)
    coverage: dict[str, JsonValue] = Field(default_factory=dict)
    collection: dict[str, JsonValue] | None = None
    discussion_exchanges: list[dict[str, JsonValue]] = Field(default_factory=list)

    def context(self) -> dict[str, JsonValue]:
        """A bounded, sourced JSON package; never includes vectors or credentials."""
        data = self.model_dump(mode="json")
        if not self.discussion_exchanges:
            data.pop("discussion_exchanges", None)
        for layer in ("m1", "m2"):
            data[layer] = [hit.context() for hit in getattr(self, layer)]
        data["details"] = [hit.context() for hit in self.details]
        return data

MATCHING_EXCERPT_BYTES = 1024
REVIEW_EXCERPT_BYTES = 4096


def decision_excerpt(text: str, max_bytes: int) -> str:
    """Keep the beginning and end of a long UTF-8 source visible."""
    raw = text.encode()
    if len(raw) <= max_bytes:
        return text
    marker = "\n[…省略中段…]\n"
    half = (max_bytes - len(marker.encode())) // 2
    return raw[:half].decode(errors="ignore") + marker + raw[-half:].decode(errors="ignore")


def recall_decision_context(context: dict) -> dict:
    """Drop retrieval diagnostics and empty optional fields from decision inputs."""
    data = {key: value for key, value in context.items() if key != "snapshot_revision"}
    if "coverage" in context:
        data["coverage"] = {
            key: value for key, value in context["coverage"].items()
            if key not in {"index", "evidence_selection", "visibility", "search_text", "recall_reason"}
        }
    optional = {
        "valid_from", "valid_to", "supersedes", "corrects", "conflict_group_id",
        "related_memory_ids", "facts", "fact_key", "event_kind",
    }
    for layer in ("m1", "m2"):
        if layer not in context:
            continue
        data[layer] = [
            {
                **hit,
                "memory": {
                    key: value for key, value in hit["memory"].items()
                    if key not in optional or value not in (None, "", [])
                },
            }
            for hit in context[layer]
        ]
    return data
