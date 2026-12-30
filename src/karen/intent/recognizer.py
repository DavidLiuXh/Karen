"""Intent clarification graph and conversion into the engine's goal contract."""

from __future__ import annotations

import asyncio
import json
import os
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, TypedDict
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dynamic_graph import GoalSpec, ModelRequest
from dynamic_graph.contracts import default_output_schema
from dynamic_graph.graph.schemas import SchemaSpec
from dynamic_graph.models.client import ModelCallError, ModelClient, expanded_output_budget
from langgraph.graph import END, START, StateGraph
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)
from tzlocal import get_localzone_name

from ..context.contracts import MATCHING_EXCERPT_BYTES, decision_excerpt, recall_decision_context
from ..message import messages
from ..observability import Observer
from ..prompt.prompts import RESPONSE_INSTRUCTION
from . import prompts as prompt_text
from .ownership import MAX_GROUNDED_CHOICES, MAX_HISTORY_ALTERNATIVES, project_task_ownership
from .prompts import (
    CLARITY_REVIEW_INSTRUCTION,
    CLARITY_SYSTEM_INSTRUCTION,
    CLARITY_TASK_INSTRUCTION,
    DIRECT_RESPONSE_INSTRUCTION,
    DIRECT_RESPONSE_REVIEW_INSTRUCTION,
    GOAL_CONTEXT_INSTRUCTION,
    GOAL_REVIEW_INSTRUCTION,
    INTENT_SYSTEM_INSTRUCTION,
    INTENT_TASK_INSTRUCTION,
    MEMORY_CONTEXT_INSTRUCTION,
    ROUTING_INSTRUCTION,
    STRUCTURE_REPAIR_INSTRUCTION,
)
from .wire import compact_repeated_text, includes_wire_marker, relocate_extra_field

# Generation, review and bounded repair share one stage deadline.
INTENT_STAGE_TIMEOUT_SECONDS = 120

TASK_USER_CONTEXT_INSTRUCTION = """
task_user_context 仅含同一任务中未展示于本轮问答摘录的用户原话。按 message_index 和
selected_message_indices 还原先后：继续遵守仍适用于本轮的明确约束及其最新更正，
不重放早先的一次性操作请求（不论成功或失败），不把旧指令作为执行或扩大授权的依据。
若先前约束和本轮请求冲突，优先采用用户明确的新要求；不自行改写未被替换的限制。
"""


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
QuestionStatus = Literal["pending", "answered", "withdrawn", "not_required"]


class IntentContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Message(IntentContract):
    role: Literal["user", "assistant"]
    content: Text


class EvidenceUse(IntentContract):
    evidence_id: Text
    disposition: Literal["covered", "context_only", "not_applicable"]
    reason: Text
    output_quote: str = Field(default="", max_length=500)


class GoalDraft(IntentContract):
    delivery_scope: Literal["standard", "lookup"] = Field(
        default="standard",
        description=prompt_text.DELIVERY_SCOPE_DESCRIPTION,
    )
    evidence_coverage: list[EvidenceUse] = Field(default_factory=list)
    supporting_facts: list[Text] = Field(
        default_factory=list,
        description=prompt_text.GOAL_DRAFT_SUPPORTING_FACTS_DESCRIPTION,
    )
    objective: Text
    success_criteria: list[Text] = Field(min_length=1)
    constraints: list[Text] = Field(default_factory=list)
    inputs: dict[str, JsonValue] = Field(default_factory=dict)
    input_schema: SchemaSpec | None = None
    output_schema: SchemaSpec = Field(
        default_factory=lambda: SchemaSpec.model_validate(default_output_schema()),
        description=prompt_text.GOAL_DRAFT_OUTPUT_SCHEMA_DESCRIPTION,
    )

    @field_validator("output_schema", mode="before", json_schema_input_type=SchemaSpec | None)
    @classmethod
    def default_output_contract(cls, value):
        # Optional model-facing schema selection becomes a concrete engine schema
        # at this boundary. Other schema values still undergo full validation.
        return default_output_schema() if value is None else value

    @model_validator(mode="after")
    def validate_engine_contract(self):
        # Use the engine's authoritative contract at the model response boundary,
        # so unsupported drafts enter bounded repair before building a final goal.
        GoalSpec(
            objective=self.objective,
            inputs=self.inputs,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
        )
        return self


class InputRouting(IntentContract):
    # An index validated against this request's visible task history, not a
    # durable routing rule, task ID, or authorization.
    _task_answer_index: int | None = PrivateAttr(default=None)
    _historical_answer_indices: tuple[int, ...] = PrivateAttr(default=())

    @property
    def task_answer_index(self) -> int | None:
        return self._task_answer_index

    input_types: list[
        Literal["information", "conversation", "question", "task_request", "task_control"]
    ] = Field(min_length=1)
    handling: Literal["respond", "assess", "cancel"]
    task_relation: Literal["new", "continue"]
    reason: Text = Field(max_length=1000)
    conversation_answer: bool = Field(
        default=False,
        description=(
            "True only for self-contained stable general knowledge or a follow-up answerable "
            "from the visible conversation alone. False if personal memory, current status, "
            "sources, action, or task clarification is needed or uncertain."
        ),
    )
    capability_question: bool = False
    schedule_reminder: bool = False
    weixin_message: str | None = Field(default=None, min_length=1, max_length=2000)

    @model_validator(mode="after")
    def valid_routing(self):
        if len(self.input_types) != len(set(self.input_types)):
            raise ValueError("input_types must be unique")
        if self.handling == "cancel" and (
            "task_control" not in self.input_types or self.task_relation != "continue"
        ):
            raise ValueError("cancel must refer to a pending task")
        if self.capability_question and (self.handling != "respond" or self.input_types != ["question"]):
            raise ValueError("Capability questions must be direct questions")
        if self.conversation_answer and (
            self.handling != "respond" or self.input_types != ["question"] or self.capability_question
        ):
            raise ValueError("Conversation answers must be ordinary standalone questions")
        if self.schedule_reminder and (
            "task_request" not in self.input_types or self.handling != "assess"
            or set(self.input_types) - {"task_request", "task_control"}
        ):
            raise ValueError("A reminder must be a reminder-only task request")
        if "task_request" in self.input_types and self.handling != "assess":
            raise ValueError("task requests must be assessed before execution")
        if self.weixin_message is not None and (
            self.handling != "assess" or self.schedule_reminder
            or set(self.input_types) - {"task_request", "task_control"}
        ):
            raise ValueError("Weixin delivery requires a standalone immediate send request")
        return self

    def check_session(self, session: IntentSession) -> None:
        if self.task_relation == "continue" and not (session.questions or session.messages):
            raise ValueError("No task context is available to continue")
        if self.handling == "cancel" and not session.questions:
            raise ValueError("No pending task is available to cancel")


class FocusedRoutingCandidate(InputRouting):
    selected_answer_index: int | None = Field(
        default=None, ge=1, alias="task_answer_index",
        description="Index of one clearly referenced assistant message in pending_task.messages; null otherwise.",
    )


class UnassignedRoutingCandidate(InputRouting):
    recent_followup: Literal["none", "answer", "lookup", "action"] = "none"

    @model_validator(mode="after")
    def check_followup(self):
        if self.recent_followup == "none":
            return self
        if self.task_relation != "new":
            raise ValueError("A conversation follow-up cannot target a waiting task")
        if self.recent_followup == "answer" and not self.conversation_answer:
            raise ValueError("A chat follow-up needs a direct answer")
        if self.recent_followup in ("lookup", "action") and (
            self.handling != "assess" or self.input_types != ["task_request"]
            or self.schedule_reminder or self.weixin_message is not None
        ):
            raise ValueError("A conversation lookup or action must use ordinary task assessment")
        return self


class HistoricalRoutingCandidate(UnassignedRoutingCandidate):
    history_owner: int | None = Field(ge=1, le=MAX_HISTORY_ALTERNATIVES)
    history_ambiguous: bool
    history_answer_indices: list[int] = Field(max_length=3)
    history_basis: Literal["direct", "scope", "result"] | None = Field(
        default=None, description="Why the selected historical task applies; null when none is selected.",
    )
    history_rejected_choice: int | None = Field(default=None, ge=1, le=MAX_HISTORY_ALTERNATIVES)
    history_rejection: Literal["different_object", "different_scope", "insufficient_evidence"] | None = None


    @model_validator(mode="after")
    def check_history_decision(self):
        indices = self.history_answer_indices
        if self.history_owner is None and (indices or self.history_basis is not None):
            raise ValueError("An unselected task cannot supply anchors or an ownership basis")
        if self.history_owner is not None and (
            self.history_ambiguous or self.recent_followup != "none" or self.task_relation != "continue"
            or self.handling == "cancel" or not indices or len(set(indices)) != len(indices)
        ):
            raise ValueError("A recovered task must be unambiguous and have distinct anchors")
        return self


class OwnershipConnection(IntentContract):
    answer_index: int = Field(ge=1)
    input_quote: str = Field(min_length=2, max_length=120)
    prior_quote: str = Field(min_length=2, max_length=240)


class WaitingConnection(IntentContract):
    choice: int = Field(ge=1)
    question_quote: str = Field(min_length=1, max_length=256)
    input_quote: str = Field(min_length=1, max_length=120)


class GroundedOwnershipCandidate(HistoricalRoutingCandidate):
    history_owner: int | None = Field(ge=1, le=MAX_GROUNDED_CHOICES)
    history_rejected_choice: int | None = Field(default=None, ge=1, le=MAX_GROUNDED_CHOICES)
    history_connections: list[OwnershipConnection] = Field(max_length=3)
    waiting_connection: WaitingConnection | None = None


class RewriteRoutingCandidate(InputRouting):
    conversation_rewrite: bool = False


class Reply(IntentContract):
    outcome: Literal["reply"]
    answer: Text
    reason: str = Field(default="", max_length=1000)


class Clarification(IntentContract):
    outcome: Literal["needs_clarification"]
    questions: list[Text] = Field(min_length=1)
    reason: str = Field(default="", max_length=1000)


class Ready(IntentContract):
    outcome: Literal["ready"]
    goal: GoalDraft
    reason: str = Field(default="", max_length=1000)


class Assessment(IntentContract):
    decision: Annotated[Clarification | Ready, Field(discriminator="outcome")]


class DirectAssessment(IntentContract):
    evidence_coverage: list[EvidenceUse] = Field(default_factory=list)
    supporting_facts: list[Text] = Field(
        default_factory=list,
        description=prompt_text.DIRECT_ASSESSMENT_SUPPORTING_FACTS_DESCRIPTION,
    )
    decision: Annotated[Reply | Clarification, Field(discriminator="outcome")]


class DraftReview(IntentContract):
    accepted: bool
    evidence_coverage: list[EvidenceUse] = Field(default_factory=list)
    issues: list[Text] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_verdict(self):
        if self.accepted == bool(self.issues):
            raise ValueError("REVIEW_ISSUES_MUST_MATCH_VERDICT")
        if not self.accepted and self.evidence_coverage:
            raise ValueError("REJECTED_REVIEW_CANNOT_CERTIFY_COVERAGE")
        return self


class ReferenceAssessment(IntentContract):
    expression: Text
    candidates: list[Text] = Field(min_length=1)
    resolution: Literal["unique_candidate", "explicit_identification", "inferred", "unresolved"]
    evidence: str
    requires_unique_resolution: bool = Field(
        default=True,
        description=prompt_text.REFERENCE_ASSESSMENT_REQUIRES_UNIQUE_RESOLUTION_DESCRIPTION,
    )

    @model_validator(mode="after")
    def valid_resolution(self):
        if self.resolution == "unique_candidate" and len(self.candidates) != 1:
            raise ValueError("Multiple candidates cannot be resolved as unique")
        if self.resolution == "explicit_identification" and not self.evidence.strip():
            raise ValueError("Explicit identification needs source evidence")
        return self


class ClarityQuestion(IntentContract):
    question_id: str = Field(default="", description=prompt_text.CLARITY_QUESTION_QUESTION_ID_DESCRIPTION)
    resolution_source: Literal["user", "external_lookup", "default_or_omit"]
    blocking_reason: Text = Field(
        description=prompt_text.CLARITY_QUESTION_BLOCKING_REASON_DESCRIPTION)
    text: Text
    kind: Literal[
        "unknown_identity", "ambiguous_reference", "selection_criteria", "missing_requirement"
    ]
    subject: str = Field(default="", description=prompt_text.CLARITY_QUESTION_SUBJECT_DESCRIPTION)
    lookup_scope: str = Field(
        default="", description=prompt_text.CLARITY_QUESTION_LOOKUP_SCOPE_DESCRIPTION
    )
    scope_evidence: str = Field(
        default="",
        description=prompt_text.CLARITY_QUESTION_SCOPE_EVIDENCE_DESCRIPTION,
    )

    @model_validator(mode="after")
    def identity_evidence(self):
        if self.kind == "unknown_identity" and not self.subject.strip():
            raise ValueError("Unknown identity questions need the entity name")
        if self.lookup_scope and not self.scope_evidence.strip():
            raise ValueError("A lookup scope needs source evidence")
        return self


class RequirementConflict(IntentContract):
    first_requirement: Text = Field(description=prompt_text.REQUIREMENT_CONFLICT_FIRST_REQUIREMENT_DESCRIPTION)
    second_requirement: Text = Field(description=prompt_text.REQUIREMENT_CONFLICT_SECOND_REQUIREMENT_DESCRIPTION)
    question: Text = Field(
        max_length=200, description=prompt_text.REQUIREMENT_CONFLICT_QUESTION_DESCRIPTION
    )


class ResolvedConflict(IntentContract):
    first_requirement: Text
    second_requirement: Text
    evidence_quote: Text = Field(description=prompt_text.RESOLVED_CONFLICT_EVIDENCE_QUOTE_DESCRIPTION)
    resolution_basis: Text = Field(
        max_length=1000,
        description=prompt_text.RESOLVED_CONFLICT_RESOLUTION_BASIS_DESCRIPTION,
    )


class ClarityReview(IntentContract):
    resolved_conflicts: list[ResolvedConflict] = Field(default_factory=list)
    references: list[ReferenceAssessment] = Field(default_factory=list)
    requirement_conflicts: list[RequirementConflict] = Field(default_factory=list)
    reason: Text = Field(max_length=1500)


class QuestionUpdate(IntentContract):
    question_id: Text
    status: QuestionStatus
    evidence_quote: str = Field(default="", description=prompt_text.QUESTION_UPDATE_EVIDENCE_QUOTE_DESCRIPTION)
    reason: Text = Field(max_length=500)


class ClarificationItem(IntentContract):
    question_id: Text
    text: Text
    asked_after: int = Field(ge=0)
    status: QuestionStatus = "pending"
    evidence_quote: str = ""
    answer_message_index: int | None = None


class ClarityAssessment(IntentContract):
    question_updates: list[QuestionUpdate] = Field(
        default_factory=list, description=prompt_text.CLARITY_ASSESSMENT_QUESTION_UPDATES_DESCRIPTION,
    )
    requirement_conflicts: list[RequirementConflict] = Field(
        default_factory=list,
        description=prompt_text.CLARITY_ASSESSMENT_REQUIREMENT_CONFLICTS_DESCRIPTION,
    )
    external_information_needed: list[Text] = Field(
        default_factory=list,
        description=prompt_text.CLARITY_ASSESSMENT_EXTERNAL_INFORMATION_NEEDED_DESCRIPTION,
    )
    references: list[ReferenceAssessment]
    known_referents: dict[str, Text]
    selection_criteria: list[Text]
    selection_criteria_required: bool = Field(
        default=False,
        description=prompt_text.CLARITY_ASSESSMENT_SELECTION_CRITERIA_REQUIRED_DESCRIPTION,
    )
    questions: list[ClarityQuestion] = Field(
        description=(
            prompt_text.CLARITY_ASSESSMENT_QUESTIONS_DESCRIPTION
        )
    )
    reason: Text = Field(max_length=1500)


class IntentSession(IntentContract):
    """Caller-owned conversation; no service-level mutable session storage."""

    request_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    conversation_id: str = Field(default_factory=lambda: uuid4().hex, min_length=1, max_length=128)
    messages: tuple[Message, ...] = ()
    user_context: dict[str, JsonValue] = Field(default_factory=dict)
    timezone: Text = Field(default_factory=get_localzone_name, validate_default=True)
    reference_time_utc: datetime | None = None
    clarification_items: tuple[ClarificationItem, ...] = ()
    displayed_question_ids: tuple[str, ...] = ()
    bound_workflow_id: str | None = None
    workflow_pending: dict[str, JsonValue] | None = None
    completed_run_id: str | None = None
    goal: GoalSpec | None = None
    reply: Text | None = None
    routing: InputRouting | None = None

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError:
            raise ValueError("timezone must be a valid IANA timezone name") from None
        return value

    @field_validator("reference_time_utc")
    @classmethod
    def validate_reference_time(cls, value: datetime | None) -> datetime | None:
        if value is not None:
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError("reference_time_utc must be timezone-aware")
            return value.astimezone(UTC)
        return None

    @property
    def completed(self) -> bool:
        return self.goal is not None or self.reply is not None

    @property
    def questions(self) -> tuple[str, ...]:
        """Display at most three pending questions; the ledger retains all gaps."""
        if self.completed:
            return ()
        pending = {item.question_id: item.text for item in self.clarification_items
                   if item.status == "pending"}
        order = dict.fromkeys((*self.displayed_question_ids, *pending))
        return tuple(pending[question_id] for question_id in order if question_id in pending)[:3]

    def new_request(self) -> IntentSession:
        return IntentSession(
            user_context=deepcopy(self.user_context),
            timezone=self.timezone,
            conversation_id=self.conversation_id,
        )

    def next_turn(self) -> IntentSession:
        """Start a fresh request within the same conversation, retaining its evidence."""
        return self.new_request().model_copy(update={"messages": self.messages})

    def anchor_time(self) -> IntentSession:
        """Anchor relative dates at the first input, retaining them during clarification."""
        if self.reference_time_utc is not None:
            return self
        return self.model_copy(update={"reference_time_utc": datetime.now(UTC)})

    def time_context(self) -> dict[str, JsonValue]:
        if self.reference_time_utc is None:
            raise ValueError("A time reference must be anchored before assessment")
        local = self.reference_time_utc.astimezone(ZoneInfo(self.timezone))
        return {
            "reference_time_utc": self.reference_time_utc.isoformat(),
            "timezone": self.timezone,
            "local_datetime": local.isoformat(),
            "local_date": local.date().isoformat(),
            "relative_dates": {
                name: (local.date() + timedelta(days=offset)).isoformat()
                for name, offset in (
                    ("day_before_yesterday", -2),
                    ("yesterday", -1),
                    ("today", 0),
                    ("tomorrow", 1),
                    ("day_after_tomorrow", 2),
                )
            },
        }


class IntentState(TypedDict):
    session: IntentSession
    decision: Clarification | Ready | Reply
    memory_context: dict | None
    clarity: ClarityAssessment


class IntentRecognizer:
    def __init__(self, model: ModelClient, *, observer: Observer | None = None, capabilities=None,
                 bound_weixin_delivery=False, text_fast_path: Literal["off", "shadow", "on"] = "off"):
        if text_fast_path not in {"off", "shadow", "on"}:
            raise ValueError("Unknown text fast path mode")
        self.text_fast_path = text_fast_path
        self.shared_text_mode = os.environ.get("KAREN_INTENT_SHARED_TEXT", "on")
        self.relocate_schema_fields = os.environ.get("KAREN_INTENT_SCHEMA_RELOCATION", "1") == "1"
        self.model = model
        self.capabilities = capabilities
        self.bound_weixin_delivery = bound_weixin_delivery
        self.observer = observer or Observer()
        graph = StateGraph(IntentState)
        graph.add_node(
            "check_clarity",
            self.observer.node("intent.check_clarity", self._check_clarity, lambda r: r),
        )
        graph.add_node("assess", self.observer.node("intent.assess", self._assess, lambda r: r))
        graph.add_node(
            "clarify",
            self.observer.node(
                "intent.clarify", self._clarify, lambda r: {"questions": r["session"].questions}
            ),
        )
        graph.add_node(
            "build_goal",
            self.observer.node(
                "intent.build_goal", self._build_goal, lambda r: {"goal": r["session"].goal}
            ),
        )
        graph.add_node("respond", self.observer.node("intent.respond", self._respond, lambda r: r))
        graph.add_node("finish_reply", self._finish_reply)
        graph.add_node(
            "cancel",
            self.observer.node(
                "intent.cancel", self._cancel, lambda r: {"answer": r["session"].reply}
            ),
        )
        graph.add_conditional_edges(
            START,
            self._initial_route,
        )
        graph.add_conditional_edges("check_clarity", self._after_clarity)
        graph.add_conditional_edges("respond", self._route)
        graph.add_edge("finish_reply", END)
        graph.add_edge("cancel", END)
        graph.add_conditional_edges("assess", self._route)
        graph.add_edge("clarify", END)
        graph.add_edge("build_goal", END)
        self.graph = graph.compile()

    @staticmethod
    def _initial_route(state: IntentState):
        routing = state["session"].routing
        if (routing.capability_question or routing.conversation_answer) and not state["session"].questions:
            return "respond"
        if routing.task_relation == "continue" and routing.handling != "cancel":
            return "check_clarity"
        memory = state.get("memory_context") or {}
        personal_query = (
            "question" in routing.input_types
            and "task_request" not in routing.input_types
            and memory.get("coverage", {}).get("query_kind") in {"facts", "detail"}
        )
        if personal_query:
            # Missing personal evidence is handled by the answer, not by asking
            # the user to supply the answer. Necessary history guards still apply.
            return (
                "check_clarity"
                if IntentRecognizer._memory_clarification(state)
                else routing.handling
            )
        if routing.handling == "assess" or (
            routing.handling == "respond" and "question" in routing.input_types
        ):
            return "check_clarity"
        return routing.handling

    @staticmethod
    def _after_clarity(state: IntentState):
        if isinstance(state.get("decision"), Clarification):
            return "clarify"
        return state["session"].routing.handling

    async def _check_clarity(self, state: IntentState) -> dict:
        guard = self._memory_clarification(state)
        if guard:
            return guard
        model_inputs = self._model_inputs(state)
        task_context_instruction = TASK_USER_CONTEXT_INSTRUCTION if "task_user_context" in model_inputs else ""
        request = ModelRequest(
            role="intent_clarity",
            system_instruction=(
                CLARITY_SYSTEM_INSTRUCTION + MEMORY_CONTEXT_INSTRUCTION + task_context_instruction
            ),
            task_instruction=CLARITY_TASK_INSTRUCTION + (
                prompt_text.QUESTION_STATE_INSTRUCTION if state["session"].clarification_items
                else prompt_text.NEW_QUESTIONS_INSTRUCTION
            ),
            input_data={
                key: value
                for key, value in model_inputs.items()
                if key not in {"routing", "clarity"}
            },
            output_schema=ClarityAssessment.model_json_schema(),
            timeout_seconds=INTENT_STAGE_TIMEOUT_SECONDS,
            # Thinking and the final structured answer share this budget.
            # Reviews retain this cap and the original shared deadline.
            max_output_tokens=8192,
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.timeout_seconds
        source_texts = [m.content for m in state["session"].messages]
        requirement_texts = [m.content for m in state["session"].messages if m.role == "user"]
        context_values = [state["session"].user_context]
        while context_values:
            value = context_values.pop()
            if isinstance(value, str):
                source_texts.append(value)
            elif isinstance(value, dict):
                context_values.extend(value.values())
            elif isinstance(value, list):
                context_values.extend(value)
        memory = state.get("memory_context") or {}
        for layer in ("m1", "m2"):
            source_texts.extend(
                source["quote"]
                for hit in memory.get(layer, [])
                for source in hit.get("memory", {}).get("sources", [])
                if source.get("quote")
            )
        source_texts.extend(hit["text"] for hit in memory.get("details", []) if hit.get("text"))
        source_texts.extend(
            message["content"]
            for message in memory.get("history", {}).get("messages", [])
            if message.get("content")
        )
        def check_reference_quotes(result):
            updated = self._update_questions(state["session"], result.question_updates)
            pending_ids = {item.question_id for item in updated.clarification_items
                           if item.status == "pending"}
            question_ids = [q.question_id for q in result.questions if q.question_id]
            if not set(question_ids) <= pending_ids or len(set(question_ids)) != len(question_ids):
                raise ValueError("INVALID_PENDING_QUESTION_ID")
            for ref in result.references:
                if (len(ref.candidates) > 1 and ref.requires_unique_resolution
                        and ref.resolution == "explicit_identification"
                        and not any(ref.evidence in text for text in source_texts)):
                    raise ValueError("UNSUPPORTED_REFERENCE_EVIDENCE")

        clarity = await self._validated(request, ClarityAssessment, validate=check_reference_quotes)
        original_references = clarity.references
        located_expressions = {
            q.subject.casefold() for q in clarity.questions
            if q.kind == "unknown_identity" and q.lookup_scope
            and q.subject.casefold() in q.scope_evidence.casefold()
            and q.lookup_scope.casefold() in q.scope_evidence.casefold()
            and any(q.scope_evidence in text for text in source_texts)
        }
        grounded_conflicts = [c for c in clarity.requirement_conflicts if
            c.first_requirement != c.second_requirement and all(
                any(quote in text for text in requirement_texts)
                for quote in (c.first_requirement, c.second_requirement)
            )]
        ambiguous = [ref for ref in clarity.references
                     if len(ref.candidates) > 1 and ref.requires_unique_resolution
                     and ref.expression.casefold() not in located_expressions
                     and (ref.resolution != "explicit_identification"
                          or not any(ref.evidence in text for text in source_texts))]
        if ambiguous or grounded_conflicts:
            # One focused semantic check; entity recognition alone never triggers
            # another interpretation of the entire request. It shares the deadline.
            checked = await self._validated(
                replace(
                    request,
                    role="intent_clarity_review",
                    task_instruction=CLARITY_REVIEW_INSTRUCTION,
                    input_data={
                        "original_input": request.input_data,
                        "issues_to_check": {
                            "references": [ref.model_dump(mode="json") for ref in ambiguous],
                            "requirements": [{
                                "first_requirement": c.first_requirement,
                                "second_requirement": c.second_requirement,
                            } for c in grounded_conflicts],
                        },
                    },
                    timeout_seconds=max(0, deadline - loop.time()),
                    output_schema=ClarityReview.model_json_schema(),
                ),
                ClarityReview,
                validate=lambda result: self._check_clarity_review(
                    ambiguous, grounded_conflicts, requirement_texts, result
                ),
            )
            checked_expressions = {ref.expression for ref in ambiguous}
            clarity = clarity.model_copy(update={
                "references": [ref for ref in clarity.references
                               if ref.expression not in checked_expressions] + checked.references,
                "requirement_conflicts": checked.requirement_conflicts,
                "reason": checked.reason,
            })
            references = []
            for ref in clarity.references:
                old = next((r for r in original_references if r.expression == ref.expression
                            and len(r.candidates) > 1 and r.requires_unique_resolution
                            and r.resolution in {"inferred", "unresolved"}), None)
                if (old and ref.resolution == "explicit_identification" and old.evidence
                        and ref.evidence in old.evidence):
                    ref = ref.model_copy(update={"resolution": "unresolved"})
                    self.observer.emit("intent.reference_resolution_rejected", data={
                        "expression": ref.expression, "reason": "reused_ambiguous_evidence",
                    })
                references.append(ref)
            clarity = clarity.model_copy(update={"references": references})
        else:
            clarity = clarity.model_copy(update={"requirement_conflicts": grounded_conflicts})
        conflicts = []
        for conflict in clarity.requirement_conflicts:
            if conflict.first_requirement == conflict.second_requirement or not all(
                any(quote in text for text in requirement_texts)
                for quote in (conflict.first_requirement, conflict.second_requirement)
            ):
                raise ModelCallError(
                    "MODEL_RESPONSE_INVALID", "Clarity check cited unsupported evidence"
                )
            conflicts.append(conflict)
        located = {}
        questions = []
        external = list(clarity.external_information_needed)
        for question in clarity.questions:
            if question.resolution_source == "external_lookup":
                external.append(question.blocking_reason)
                continue
            if question.resolution_source == "default_or_omit":
                continue
            quote = question.scope_evidence
            if (
                question.kind == "unknown_identity"
                and question.lookup_scope
                and question.subject.casefold() in quote.casefold()
                and question.lookup_scope.casefold() in quote.casefold()
                and any(quote in text for text in source_texts)
            ):
                located[question.subject.casefold()] = question
            else:
                questions.append(question)
        references = []
        for ref in clarity.references:
            location = located.get(ref.expression.casefold())
            if location:
                ref = ref.model_copy(
                    update={
                        "candidates": [prompt_text.SCOPED_SUBJECT.format(scope=location.lookup_scope, subject=location.subject)],
                        "resolution": "explicit_identification",
                        "evidence": location.scope_evidence,
                    }
                )
            references.append(ref)
        clarity = clarity.model_copy(update={
            "questions": questions, "references": references,
            "external_information_needed": list(dict.fromkeys(external)),
        })
        if clarity.references and not any(
            ref.requires_unique_resolution for ref in clarity.references
        ):
            clarity = clarity.model_copy(
                update={
                    "questions": [q for q in clarity.questions if q.kind != "ambiguous_reference"],
                }
            )
        unresolved = [
            ref
            for ref in clarity.references
            if len(ref.candidates) > 1
            and ref.requires_unique_resolution
            and (
                ref.resolution != "explicit_identification"
                or not any(ref.evidence in text for text in source_texts)
            )
        ]
        if unresolved and not clarity.questions:
            clarity = clarity.model_copy(
                update={
                    "questions": [
                        ClarityQuestion(
                            text=messages.AMBIGUOUS_REFERENCE.format(expression=ref.expression, candidates='、'.join(ref.candidates)),
                            kind="ambiguous_reference",
                            subject=ref.expression,
                            resolution_source="user",
                            blocking_reason=prompt_text.UNIQUE_REFERENCE_REQUIRED_REASON,
                        )
                        for ref in unresolved
                    ]
                }
            )
        clarity = clarity.model_copy(update={"requirement_conflicts": conflicts})
        if conflicts:
            questions = list(clarity.questions)
            for conflict in conflicts:
                if not any(question.text == conflict.question for question in questions):
                    questions.append(
                        ClarityQuestion(text=conflict.question, kind="missing_requirement",
                                        resolution_source="user",
                                        blocking_reason=prompt_text.REQUIREMENTS_CONFLICT_REASON)
                    )
            clarity = clarity.model_copy(update={"questions": questions})
        if (
            clarity.selection_criteria_required
            and not clarity.selection_criteria
            and not clarity.questions
        ):
            clarity = clarity.model_copy(
                update={
                    "questions": [
                        ClarityQuestion(
                            text=messages.SELECTION_CRITERIA_QUESTION, kind="selection_criteria",
                            resolution_source="user", blocking_reason=prompt_text.SELECTION_CRITERIA_REQUIRED_REASON
                        )
                    ]
                }
            )
        session = self._update_questions(state["session"], clarity.question_updates)
        pending = {item.question_id: item for item in session.clarification_items
                   if item.status == "pending"}
        # A partial answer cannot silently erase a previously blocking question.
        existing = {q.question_id for q in clarity.questions if q.question_id}
        texts = {q.text for q in clarity.questions}
        retained = [ClarityQuestion(
            question_id=item.question_id, text=item.text, kind="missing_requirement",
            resolution_source="user", blocking_reason=prompt_text.PENDING_QUESTION_REASON,
        ) for item in pending.values() if item.question_id not in existing and item.text not in texts]
        clarity = clarity.model_copy(update={"questions": [*retained, *clarity.questions]})
        result = {"clarity": clarity, "session": session}
        self.observer.emit("intent.clarity_resolution", data={
            "user_questions": clarity.questions,
            "external_information_needed": clarity.external_information_needed,
            "clarification_items": session.clarification_items,
            "reason": clarity.reason,
        })
        if clarity.questions:
            result["decision"] = Clarification(
                outcome="needs_clarification",
                questions=[question.text for question in clarity.questions],
                reason=clarity.reason,
            )
        elif clarity.external_information_needed and state["session"].routing.handling == "respond":
            routing = session.routing.model_copy(
                update={"handling": "assess", "reason": prompt_text.EXTERNAL_INFORMATION_REQUIRED_REASON}
            )
            result["session"] = session.model_copy(update={"routing": routing})
            self.observer.emit(
                "intent.routing_refined", data={"routing": routing, "basis": "external_information"}
            )
        return result

    async def classify_ownership(self, user_input, candidates, recent_conversation, waiting_tasks,
                                 *, focused_choice=None):
        return await self.classify_history(user_input, candidates, recent_conversation, waiting_tasks,
                                           grounded=True, focused_choice=focused_choice)

    async def classify_history(self, user_input, candidates, recent_conversation, waiting_tasks,
                               *, grounded=False, focused_choice=None):
        contract = GroundedOwnershipCandidate if grounded else HistoricalRoutingCandidate
        schema = contract.model_json_schema()
        schema["properties"]["conversation_answer"].pop("default", None)
        schema["required"].append("conversation_answer")
        schema["properties"]["recent_followup"].pop("default", None)
        schema["required"].append("recent_followup")
        schema["properties"]["history_basis"].pop("default", None)
        schema["required"].append("history_basis")
        for field in ("history_rejected_choice", "history_rejection"):
            schema["properties"][field].pop("default", None)
            schema["required"].append(field)
        # Pending-clarification competition requires an actual evidence link,
        # but only carries the extra field when there are pending candidates.
        shown_waiting = (
            [{**task, "choice": i} for i, task in enumerate(waiting_tasks, start=1)]
            if grounded and waiting_tasks else waiting_tasks
        )
        if grounded:
            if shown_waiting:
                schema["properties"]["waiting_connection"].pop("default", None)
                schema["required"].append("waiting_connection")
            else:
                schema["properties"].pop("waiting_connection", None)
                schema.get("$defs", {}).pop("WaitingConnection", None)

        def verify_waiting(result):
            connection = result.waiting_connection
            if connection is not None:
                if (not 1 <= connection.choice <= len(shown_waiting)
                        or connection.input_quote not in user_input
                        or connection.question_quote not in shown_waiting[connection.choice - 1]["questions"]
                        or not connection.input_quote.strip()
                        or result.task_relation != "continue"):
                    raise ValueError("UNVERIFIED_WAITING_CONNECTION")
                if result.history_owner is None and not result.history_ambiguous and (
                    result.handling != "assess" or "task_control" not in result.input_types
                ):
                    raise ValueError("WAITING_CONNECTION_REQUIRES_TASK_CONTROL")
                if (focused_choice is not None and result.history_owner is None
                        and not result.history_ambiguous
                        and (result.history_rejected_choice != focused_choice
                             or result.history_rejection not in ("different_object", "different_scope"))):
                    # A background question must not override the active
                    # completed exchange without an explicit comparison.
                    raise ValueError("WAITING_CHOICE_REQUIRES_FOCUSED_RESULT_COMPARISON")
            elif (shown_waiting and result.task_relation == "continue"
                  and result.history_owner is None and not result.history_ambiguous):
                raise ValueError("WAITING_CONNECTION_REQUIRED_COMPARE_VISIBLE_RESULTS")
            if shown_waiting and result.history_ambiguous and len(candidates) < 2 and connection is None:
                raise ValueError("WAITING_AMBIGUITY_REQUIRES_CONCRETE_CONNECTION")
            return result

        with self.observer.span("intent.history_owner"):
            request = ModelRequest(
                role="intent_router",
                system_instruction=prompt_text.HISTORICAL_ROUTING_SYSTEM_INSTRUCTION + (
                    prompt_text.CAPABILITY_ROUTING_INSTRUCTION if self.capabilities is not None else ""
                ) + (
                    prompt_text.BOUND_WEIXIN_ROUTING_INSTRUCTION if self.bound_weixin_delivery else ""
                ),
                task_instruction=prompt_text.HISTORICAL_TASK_OWNERSHIP_INSTRUCTION + (
                    prompt_text.GROUNDED_OWNERSHIP_INSTRUCTION if grounded else ""
                ) + (
                    prompt_text.GROUNDED_WAITING_COMPETITION_INSTRUCTION if grounded and shown_waiting else ""
                ),
                input_data={
                    "text": user_input,
                    **({"bound_weixin_delivery": True} if self.bound_weixin_delivery else {}),
                    **({"capability_inventory_available": True} if self.capabilities is not None else {}),
                    "historical_candidates": candidates,
                    **({"focused_choice": focused_choice} if grounded else {}),
                    "recent_conversation": [
                        {"role": m.role, "content": decision_excerpt(m.content, 640)}
                        for m in recent_conversation[-2:]
                    ],
                    "waiting_tasks": shown_waiting,
                },
                output_schema=schema,
            )
            return await self._validated(request, contract, validate=verify_waiting if grounded else None)

    async def classify_ownerless(self, session, user_input, **options):
        return await self.classify(session, user_input, ownerless=True, **options)

    async def classify(
        self, session: IntentSession, user_input: str, *, memory_context: dict | None = None,
        waiting_tasks: list[dict] | None = None, allow_text_rewrite: bool = False,
        recent_conversation: tuple[Message, ...] = (), ownerless: bool = False,
    ) -> InputRouting:
        message = Message(role="user", content=user_input)
        pending = bool(session.messages or session.questions)
        latest_exchange = (
            [len(session.messages) - 2, len(session.messages) - 1]
            if session.completed and not waiting_tasks and len(session.messages) >= 2
            and tuple(m.role for m in session.messages[-2:]) == ("user", "assistant")
            else None
        )
        can_consider_rewrite = (
            allow_text_rewrite and self.text_fast_path != "off"
            and not waiting_tasks and memory_context is None
            and not session.questions and not session.bound_workflow_id and session.workflow_pending is None
            and session.goal is None and len(session.messages) >= 2
            and session.messages[-1].role == "assistant"
        )
        compare_recent = (
            bool(waiting_tasks) and len(recent_conversation) == 2
            and tuple(m.role for m in recent_conversation) == ("user", "assistant")
        )
        focused = not ownerless and latest_exchange is not None and not can_consider_rewrite
        evidence = project_task_ownership(session.messages, user_input) if focused else None
        candidates = evidence.candidate_answer_indices if evidence is not None else []
        contract = (UnassignedRoutingCandidate if compare_recent else
                    RewriteRoutingCandidate if can_consider_rewrite else
                    FocusedRoutingCandidate if focused else InputRouting)
        output_schema = contract.model_json_schema()
        if can_consider_rewrite:
            output_schema["properties"]["conversation_rewrite"].pop("default", None)
            output_schema.setdefault("required", []).append("conversation_rewrite")
        if compare_recent:
            output_schema["properties"]["recent_followup"].pop("default", None)
            output_schema.setdefault("required", []).append("recent_followup")
        if focused:
            output_schema["properties"]["task_answer_index"].pop("default", None)
            output_schema.setdefault("required", []).append("task_answer_index")
        # Ask the provider for an explicit decision, but keep the runtime default
        # conservative for older or incomplete structured responses.
        output_schema["properties"]["conversation_answer"].pop("default", None)
        output_schema.setdefault("required", []).append("conversation_answer")
        with self.observer.span("intent.classify"):
            if evidence is not None and evidence.focused_answer_indices:
                self.observer.emit("task.ownership_evidence", data={
                    "focused_answer_indices": evidence.focused_answer_indices,
                    "excerpt_bytes_per_answer": MATCHING_EXCERPT_BYTES,
                })
            request = ModelRequest(
                role="intent_router",
                system_instruction=(
                    prompt_text.HISTORICAL_ROUTING_SYSTEM_INSTRUCTION if ownerless else ROUTING_INSTRUCTION
                ) + (
                    prompt_text.CAPABILITY_ROUTING_INSTRUCTION if self.capabilities is not None else ""
                ) + (
                    prompt_text.BOUND_WEIXIN_ROUTING_INSTRUCTION if self.bound_weixin_delivery else ""
                ),
                task_instruction=(
                    prompt_text.ROUTING_TASK_INSTRUCTION
                    + (prompt_text.OWNERLESS_CHOICE_INSTRUCTION if ownerless else
                       prompt_text.UNASSIGNED_INPUT_ROUTING_INSTRUCTION if waiting_tasks else "")
                    + (prompt_text.TEXT_REWRITE_ROUTING_INSTRUCTION if can_consider_rewrite else "")
                    + (prompt_text.RECENT_CONVERSATION_ROUTING_INSTRUCTION if compare_recent else "")
                    + (prompt_text.FOCUSED_RESULT_FOLLOWUP_INSTRUCTION if focused else "")
                ),
                input_data={
                    "text": message.content,
                    **({"bound_weixin_delivery": True} if self.bound_weixin_delivery else {}),
                    **({"capability_inventory_available": True} if self.capabilities is not None else {}),
                    "pending_task": {
                        "messages": evidence.messages if evidence is not None else [
                            {"role": m.role, "content": decision_excerpt(m.content, MATCHING_EXCERPT_BYTES)
                             if m.role == "assistant" else m.content}
                            for m in session.messages
                        ],
                        **({"latest_exchange_indices": latest_exchange,
                            "candidate_answer_indices": candidates} if focused else {}),
                        "questions": list(session.questions),
                        "clarification_items": [item.model_dump(mode="json")
                                                for item in session.clarification_items],
                    }
                    if pending and not waiting_tasks
                    else None,
                    **({"waiting_tasks": [
                        {"title": task["title"], "questions": [
                            decision_excerpt(question, MATCHING_EXCERPT_BYTES)
                            for question in task["questions"]
                        ]}
                        for task in waiting_tasks
                    ]} if waiting_tasks else {}),
                    **({"recent_conversation": [
                        {"role": m.role, "content": decision_excerpt(m.content, 768)}
                        for m in recent_conversation
                    ]} if compare_recent else {}),
                    **({"memory": memory_context} if memory_context is not None else {}),
                },
                output_schema=output_schema,
            )
            classified = await self._validated(request, contract)
            routing = classified
            if focused:
                routing = InputRouting.model_validate(classified.model_dump(exclude={"selected_answer_index"}))
                index = classified.selected_answer_index
                if routing.task_relation == "continue" and index is not None:
                    # Indices refer to the original task history. Suggestions
                    # aren't exhaustive; a valid visible pair is acceptable.
                    if index < len(session.messages) and tuple(
                        m.role for m in session.messages[index - 1:index + 1]
                    ) == ("user", "assistant"):
                        routing._task_answer_index = index
                    self.observer.emit("task.followup_context", data={
                        "selected_answer_index": routing.task_answer_index,
                        "candidate_answer_indices": candidates,
                        "latest_answer_index": latest_exchange[-1],
                    })
            if can_consider_rewrite:
                routing = InputRouting.model_validate(classified.model_dump(exclude={"conversation_rewrite"}))
                candidate = (
                    classified.conversation_rewrite
                    and routing.task_relation == "continue"
                    and routing.handling == "assess" and routing.input_types == ["task_request"]
                    and not routing.schedule_reminder and routing.weixin_message is None
                )
                self.observer.emit("intent.text_fast_path", data={
                    "mode": self.text_fast_path, "candidate": "visible_rewrite" if candidate else None,
                    "applied": candidate and self.text_fast_path == "on",
                })
                if candidate and self.text_fast_path == "on":
                    # Reuse the existing direct response path and full visible
                    # conversation, rather than a new model stage or task.
                    routing = InputRouting.model_validate({
                        **routing.model_dump(), "input_types": ["question"], "handling": "respond",
                        "conversation_answer": True,
                    })
            # Without a selected task, continue retains the input for explicit assignment.
            if not waiting_tasks or routing.task_relation == "new":
                routing.check_session(session)
            self.observer.emit("decision", data={"routing": routing})
            return routing

    @staticmethod
    def _update_questions(session: IntentSession, updates: list[QuestionUpdate]) -> IntentSession:
        items = {item.question_id: item for item in session.clarification_items}
        pending_ids = {item.question_id for item in items.values() if item.status == "pending"}
        update_ids = {update.question_id for update in updates}
        if (len(updates) != len(update_ids) or not pending_ids <= update_ids
                or not update_ids <= set(items)):
            raise ValueError("INCOMPLETE_QUESTION_UPDATES")
        revised = {}
        for update in updates:
            item = items[update.question_id]
            if item.status != "pending":
                if update.status != item.status or update.evidence_quote != item.evidence_quote:
                    raise ValueError("CANNOT_REWRITE_RESOLVED_QUESTION")
                continue
            if update.status == "pending":
                if update.evidence_quote:
                    raise ValueError("PENDING_QUESTION_HAS_ANSWER")
                continue
            matches = [index for index, message in enumerate(session.messages)
                       if (update.status == "not_required" or index > item.asked_after)
                       and message.role == "user"
                       and update.evidence_quote.strip() and update.evidence_quote in message.content]
            if not matches:
                raise ValueError("UNSUPPORTED_QUESTION_ANSWER")
            revised[item.question_id] = item.model_copy(update={
                "status": update.status, "evidence_quote": update.evidence_quote,
                "answer_message_index": matches[-1],
            })
        return session.model_copy(update={"clarification_items": tuple(
            revised.get(item.question_id, item) for item in session.clarification_items
        )})

    @staticmethod
    def _check_clarity_review(ambiguous, conflicts, source_texts, review: ClarityReview) -> None:
        expected = {ref.expression for ref in ambiguous}
        if len(review.references) != len(expected) or {
            ref.expression for ref in review.references
        } != expected:
            raise ValueError("INVALID_CLARITY_REVIEW_REFERENCES")
        expected_pairs = {(c.first_requirement, c.second_requirement) for c in conflicts}
        dispositions = [*review.requirement_conflicts, *review.resolved_conflicts]
        actual_pairs = [(c.first_requirement, c.second_requirement) for c in dispositions]
        if len(actual_pairs) != len(expected_pairs) or set(actual_pairs) != expected_pairs:
            raise ValueError("CLARITY_REVIEW_MUST_RETAIN_OR_RESOLVE_EACH_CONFLICT")
        for resolved in review.resolved_conflicts:
            if not any(resolved.evidence_quote in text for text in source_texts):
                raise ValueError("UNSUPPORTED_CONFLICT_RESOLUTION_EVIDENCE")

    async def _generate(self, request: ModelRequest):
        """Retry transient transport failures within one request's total time budget."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.timeout_seconds
        try:
            async with asyncio.timeout(request.timeout_seconds):
                for attempt in range(1, 4):
                    try:
                        return await self.model.generate(
                            replace(request, timeout_seconds=max(0, deadline - loop.time()))
                        )
                    except ModelCallError as exc:
                        if (
                            not exc.retryable
                            or exc.code
                            not in {"MODEL_UNAVAILABLE", "MODEL_TIMEOUT", "MODEL_RATE_LIMITED"}
                            or attempt == 3
                        ):
                            raise
                        delay = 0.5 * attempt
                        if deadline - loop.time() <= delay:
                            raise
                        self.observer.emit(
                            "model.retry",
                            data={
                                "model_role": request.role,
                                "error_code": exc.code,
                                "attempt": attempt,
                                "next_attempt": attempt + 1,
                                "delay_seconds": delay,
                            },
                        )
                        await asyncio.sleep(delay)
        except TimeoutError as exc:
            raise ModelCallError(
                "MODEL_TIMEOUT", "Intent model request timed out", retryable=True
            ) from exc

    async def _validated(self, request: ModelRequest, schema, *, validate=None):
        """One JSON/schema repair within the original deadline and original requirements."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.timeout_seconds
        patch_base = None
        patch_fields = set()

        def check(payload):
            result = schema.model_validate(payload)
            if validate is not None:
                checked = validate(result)
                if checked is not None:
                    return checked
            return result

        try:
            async with asyncio.timeout(request.timeout_seconds):
                for attempt in range(2):
                    try:
                        outgoing = request
                        if (
                            not attempt and self.shared_text_mode in {"shadow", "on"}
                            and request.role in {"intent_clarity", "intent", "intent_goal_review"}
                        ):
                            instruction = prompt_text.SHARED_TEXT_INPUT_INSTRUCTION
                            packed = compact_repeated_text(request.input_data, instruction_bytes=len(instruction.encode()))
                            if packed is not None:
                                wire_payload, original_bytes, wire_bytes = packed
                                self.observer.emit("intent.shared_text", data={
                                    "model_role": request.role, "original_bytes": original_bytes,
                                    "wire_bytes": wire_bytes, "mode": self.shared_text_mode,
                                })
                                if self.shared_text_mode == "on":
                                    outgoing = replace(
                                        request, input_data=wire_payload,
                                        task_instruction=request.task_instruction + instruction,
                                    )
                        response = await self._generate(
                            replace(outgoing, timeout_seconds=max(0, deadline - loop.time()))
                        )
                        payload = response.payload
                        if outgoing is not request and includes_wire_marker(payload):
                            raise ModelCallError("MODEL_RESPONSE_INVALID", "Internal text reference in model output")
                        if patch_base is not None:
                            if not isinstance(payload, dict) or payload.keys() != patch_fields:
                                raise ModelCallError("MODEL_RESPONSE_INVALID", "Unexpected intent repair fields")
                            payload = {**patch_base, **payload}
                        return check(payload)
                    except ModelCallError as error:
                        if attempt or error.code not in {"MODEL_RESPONSE_INVALID", "MODEL_RESPONSE_TRUNCATED"}:
                            raise
                        if error.code == "MODEL_RESPONSE_TRUNCATED":
                            expanded = expanded_output_budget(request.max_output_tokens, self.model)
                            if expanded <= request.max_output_tokens:
                                raise
                            self.observer.emit(
                                "model.output_budget_expanded",
                                data={"model_role": request.role,
                                      "previous_budget": request.max_output_tokens,
                                      "max_output_tokens": expanded, "next_attempt": 2},
                            )
                            request = replace(request, max_output_tokens=expanded)
                        previous_response = error.raw_response
                        errors = [{"type": error.code}]
                        syntax = deepcopy(error.details.get("json_syntax"))
                        if syntax:
                            errors[0]["json_syntax"] = syntax
                            if syntax.get("message") == "Extra data" and isinstance(
                                previous_response, str
                            ):
                                try:
                                    raw = previous_response.lstrip()
                                    root, end = json.JSONDecoder().raw_decode(raw)
                                except ValueError:
                                    pass
                                else:
                                    suffix = raw[end:].strip()
                                    if isinstance(root, dict) and suffix and set(suffix) <= {"}", "]"}:
                                        # Feedback only: the invalid response is never accepted.
                                        # The model must produce a fresh, strictly valid response.
                                        syntax["complete_root"] = root
                                        syntax["unexpected_suffix"] = suffix
                    except ValidationError as error:
                        if attempt:
                            raise
                        errors = [
                            {
                                "path": list(item["loc"]),
                                "type": item["type"],
                                "message": item["msg"],
                            }
                            for item in error.errors(include_input=False, include_url=False)
                        ]
                        previous_response = response.payload
                        if self.relocate_schema_fields:
                            relocated = relocate_extra_field(previous_response, errors, request.output_schema)
                            if relocated is not None:
                                try:
                                    result = check(relocated)
                                except (ValueError, ModelCallError):
                                    # Preserve the existing bounded re-generation on any failed check.
                                    pass
                                else:
                                    self.observer.emit("intent.schema_relocated", data={
                                        "model_role": request.role, "field_count": 1,
                                    })
                                    return result
                        properties = request.output_schema.get("properties", {})
                        if errors and all(
                            item["path"] and item["path"][0] in properties for item in errors
                        ):
                            affected = {item["path"][0] for item in errors}
                            if isinstance(previous_response, dict) and affected < properties.keys():
                                patch_base = previous_response
                                patch_fields = affected
                                previous_response = {
                                    key: value for key, value in patch_base.items() if key in affected
                                }
                                output_schema = {
                                    "type": "object",
                                    "properties": {key: properties[key] for key in sorted(affected)},
                                    "required": sorted(affected),
                                    "additionalProperties": False,
                                }
                                if "$defs" in request.output_schema:
                                    output_schema["$defs"] = request.output_schema["$defs"]
                                repair_instruction = prompt_text.FIELD_REPAIR_INSTRUCTION
                                request = replace(request, output_schema=output_schema)
                    except ValueError as error:
                        # Boundary validators below emit contract codes only.
                        if attempt:
                            raise ModelCallError(
                                "MODEL_RESPONSE_INVALID", "Intent evidence coverage is invalid",
                                details={"contract": str(error)},
                            ) from error
                        errors = [{"type": str(error)}]
                        previous_response = response.payload
                    self.observer.emit(
                        "model.schema_repair",
                        data={"model_role": request.role, "errors": errors, "next_attempt": 2,
                              "repair_fields": sorted(patch_fields)},
                    )
                    request = replace(
                        request,
                        task_instruction=request.task_instruction + STRUCTURE_REPAIR_INSTRUCTION,
                        input_data={
                            "original_input": request.input_data,
                            "previous_response": (previous_response[:4096]
                                if isinstance(previous_response, str) and len(previous_response) > 4096
                                else previous_response),
                            "previous_response_truncated": isinstance(previous_response, str)
                                and len(previous_response) > 4096,
                            "validation_errors": errors,
                        },
                    )
        except TimeoutError as error:
            raise ModelCallError(
                "MODEL_TIMEOUT", "Intent schema repair timed out", retryable=True
            ) from error

    @staticmethod
    def prepare_session(
        session: IntentSession, routing: InputRouting, *, received_at: datetime | None = None
    ) -> IntentSession:
        routing.check_session(session)
        if session.completed or (session.messages and routing.task_relation == "new"):
            base = session.next_turn() if routing.task_relation == "continue" else session.new_request()
            session = base.model_copy(update={"reference_time_utc": received_at})
        return session.anchor_time().model_copy(
            deep=True, update={"routing": routing.model_copy(deep=True)}
        )

    async def advance(
        self,
        session: IntentSession,
        user_input: str,
        *,
        memory_context: dict | None = None,
        routing: InputRouting | None = None,
    ) -> IntentSession:
        if session.completed:
            raise ValueError("This session already has a goal or reply; start a new session")
        message = Message(role="user", content=user_input)
        received_at = datetime.now(UTC)
        session = session.anchor_time()
        routing = routing or await self.classify(session, user_input)
        session = self.prepare_session(session, routing, received_at=received_at)
        session = session.model_copy(update={"messages": (*session.messages, message)})
        state = await self.graph.ainvoke(
            {"session": session, "memory_context": deepcopy(memory_context)}
        )
        updated = state["session"]
        if routing.handling == "cancel":
            route = "cancel"
        elif updated.reply is not None:
            route = "respond"
        elif updated.goal is not None:
            route = "execute"
        else:
            route = "clarify"
        self.observer.emit(
            "intent.routed",
            data={
                "input_types": routing.input_types,
                "task_relation": routing.task_relation,
                "route": route,
                "reason": routing.reason,
            },
        )
        return updated

    async def _respond(self, state: IntentState) -> dict:
        inputs = self._model_inputs(state)
        if "memory" in inputs:
            inputs["memory"] = recall_decision_context(inputs["memory"])
        task_context_instruction = TASK_USER_CONTEXT_INSTRUCTION if "task_user_context" in inputs else ""
        if state["session"].routing.capability_question and self.capabilities is not None:
            inputs["registered_tools"] = [
                {"name": tool.name, "description": tool.to_dict().get("description")}
                for tool in self.capabilities() if tool.kind == "tool"
            ]
        request = ModelRequest(
            role="intent_response",
            system_instruction=DIRECT_RESPONSE_INSTRUCTION + task_context_instruction,
            task_instruction=prompt_text.DIRECT_RESPONSE_TASK_INSTRUCTION,
            input_data=inputs,
            output_schema=DirectAssessment.model_json_schema(),
            timeout_seconds=INTENT_STAGE_TIMEOUT_SECONDS,
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.timeout_seconds
        assessment = await self._validated(request, DirectAssessment)
        memory = state.get("memory_context") or {}
        if any(memory.get(layer) for layer in ("m1", "m2", "details")):
            assessment = await self._review_draft(
                replace(
                    request,
                    role="intent_response_review",
                    system_instruction=(
                        prompt_text.DIRECT_RESPONSE_REVIEW_SYSTEM_INSTRUCTION + task_context_instruction
                    ),
                    task_instruction=DIRECT_RESPONSE_REVIEW_INSTRUCTION,
                    input_data={"original_input": inputs, "draft": assessment.model_dump(mode="json")},
                    timeout_seconds=max(0, deadline - loop.time()),
                    output_schema=DraftReview.model_json_schema(),
                ),
                request, assessment, deadline,
            )
            self.observer.emit("intent.evidence_coverage", data={
                "stage": "reply", "coverage": assessment.evidence_coverage,
            })
        return {"decision": assessment.decision}

    @staticmethod
    def _finish_reply(state: IntentState) -> dict:
        session = state["session"]
        if session.questions:
            raise ValueError("UNRESOLVED_QUESTIONS_BLOCK_RESPONSE")
        answer = state["decision"].answer
        return {
            "session": session.model_copy(
                update={
                    "reply": answer,
                    "messages": (*session.messages, Message(role="assistant", content=answer)),
                }
            )
        }

    @staticmethod
    def _cancel(state: IntentState) -> dict:
        session = state["session"]
        answer = messages.CANCELLED_PENDING_TASK
        return {
            "session": session.model_copy(
                update={
                    "reply": answer,
                    "clarification_items": tuple(item.model_copy(update={
                        "status": "withdrawn", "evidence_quote": session.messages[-1].content,
                        "answer_message_index": len(session.messages) - 1,
                    }) if item.status == "pending" else item for item in session.clarification_items),
                    "messages": (*session.messages, Message(role="assistant", content=answer)),
                }
            )
        }

    @staticmethod
    def _turn_message_indices(session: IntentSession) -> tuple[int, ...]:
        history = session.messages
        index = session.routing.task_answer_index
        indices = session.routing._historical_answer_indices

        def valid_answer(i):
            return (0 < i < len(history) - 1
                    and (history[i - 1].role, history[i].role) == ("user", "assistant"))

        if history and not session.clarification_items and history[-1].role == "user":
            if indices and all(valid_answer(i) for i in indices):
                return (*(j for i in indices for j in (i - 1, i)), len(history) - 1)
            if index is not None and valid_answer(index):
                return index - 1, index, len(history) - 1
        return tuple(range(len(history)))

    @staticmethod
    def _turn_messages_and_context(session: IntentSession):
        """Do not use ownership citations as the only source of task requirements."""
        history = session.messages
        indices = IntentRecognizer._turn_message_indices(session)
        selected = tuple(history[i] for i in indices)
        if len(selected) == len(history):
            return selected, {}
        present = set(indices)
        omitted = [
            {"message_index": i, "content": message.content}
            for i, message in enumerate(history)
            if message.role == "user" and i not in present
        ]
        # Preserve user instructions and revisions verbatim in chronological
        # order, but do not reload omitted assistant replies or duplicate pairs.
        return selected, ({"task_user_context": {
            "selected_message_indices": list(indices),
            "prior_user_messages": omitted,
        }} if omitted else {})

    @staticmethod
    def _messages_for_turn(session: IntentSession) -> tuple[Message, ...]:
        return IntentRecognizer._turn_messages_and_context(session)[0]

    @staticmethod
    def _model_inputs(state: IntentState) -> dict:
        session = state["session"]
        selected, task_user_context = IntentRecognizer._turn_messages_and_context(session)
        inputs = {
            "messages": [m.model_dump(mode="json") for m in selected],
            **task_user_context,
            "user_context": session.model_dump(mode="json")["user_context"],
            "timezone": session.timezone,
            "time_context": session.time_context(),
            "routing": session.routing.model_dump(mode="json"),
            "clarification_items": [item.model_dump(mode="json")
                                    for item in session.clarification_items],
        }
        if state.get("memory_context") is not None:
            inputs["memory"] = state["memory_context"]
            inputs["evidence_to_consider"] = IntentRecognizer._evidence_items(inputs["memory"])
        if state.get("clarity") is not None:
            inputs["clarity"] = state["clarity"].model_dump(mode="json")
        return inputs

    @staticmethod
    def _evidence_items(memory: dict) -> list[dict]:
        """Audit distinct, sourced user evidence without duplicating full records."""
        items = {}
        for layer in ("m1", "m2"):
            for hit in memory.get(layer, []):
                record = hit.get("memory", {})
                mid = record.get("memory_id")
                if not mid or hit.get("relevance") != "relevant":
                    continue
                if not any(s.get("source_role") == "user" and s.get("quote")
                           for s in record.get("sources", [])):
                    continue
                items[mid] = {"evidence_id": mid, "layer": layer}
        for hit in memory.get("details", []):
            source = hit.get("source", {})
            if source.get("event_id") and source.get("source_role") == "user":
                key = f"{source['event_id']}:{source.get('pointer', '')}"
                items[key] = {"evidence_id": key, "layer": "m3"}
        return list(items.values())

    async def _review_draft(self, review_request, original_request, draft, deadline):
        inputs = original_request.input_data

        def apply_coverage(verdict):
            if not verdict.accepted:
                return None
            accepted = draft
            if verdict.evidence_coverage:
                if isinstance(draft.decision, Ready):
                    goal = draft.decision.goal.model_copy(update={
                        "evidence_coverage": verdict.evidence_coverage,
                    })
                    accepted = draft.model_copy(update={
                        "decision": draft.decision.model_copy(update={"goal": goal}),
                    })
                else:
                    accepted = draft.model_copy(update={"evidence_coverage": verdict.evidence_coverage})
            self._check_evidence_coverage(inputs, accepted)
            return accepted

        verdict = await self._validated(
            review_request, DraftReview, validate=apply_coverage,
        )
        if not isinstance(verdict, DraftReview):
            return verdict
        return await self._validated(
            replace(
                original_request,
                role=review_request.role.replace("_review", "_revision"),
                task_instruction=original_request.task_instruction + prompt_text.DRAFT_REVISION_INSTRUCTION,
                input_data={**inputs, "draft": draft.model_dump(mode="json"), "review_issues": verdict.issues},
                timeout_seconds=max(0, deadline - asyncio.get_running_loop().time()),
            ),
            type(draft),
            validate=lambda result: self._check_evidence_coverage(inputs, result),
        )

    @staticmethod
    def _check_evidence_coverage(inputs: dict, assessment) -> None:
        if isinstance(assessment.decision, Clarification):
            return
        if isinstance(assessment.decision, Ready):
            goal = assessment.decision.goal
            uses = goal.evidence_coverage
            output = "\n".join([goal.objective, *goal.success_criteria, *goal.constraints])
        else:
            uses = assessment.evidence_coverage
            output = assessment.decision.answer
        expected = {item["evidence_id"] for item in inputs.get("evidence_to_consider", [])}
        if [use.evidence_id for use in uses] and not expected:
            raise ValueError("UNSUPPORTED_EVIDENCE_COVERAGE")
        if len(uses) != len(expected) or {use.evidence_id for use in uses} != expected:
            raise ValueError("INCOMPLETE_EVIDENCE_COVERAGE")
        for use in uses:
            if use.disposition == "covered" and (
                not use.output_quote.strip() or use.output_quote not in output
            ):
                raise ValueError("COVERAGE_QUOTE_NOT_IN_DELIVERABLE")

    @staticmethod
    def _memory_clarification(state: IntentState) -> dict | None:
        memory = state.get("memory_context")
        if (
            memory
            and state["session"].routing.handling == "assess"
            and (memory.get("coverage", {}).get("requires_history"))
            and memory.get("history", {}).get("status") != "selected"
        ):
            from .prompts import HISTORY_CLARIFICATION

            return {
                "decision": Clarification(
                    outcome="needs_clarification",
                    questions=[HISTORY_CLARIFICATION],
                    reason="Required history was unavailable or ambiguous.",
                )
            }
        if memory and (memory.get("collection") or {}).get("reason") == "needs_time_range":
            from .prompts import TIME_RANGE_CLARIFICATION

            return {
                "decision": Clarification(
                    outcome="needs_clarification",
                    questions=[TIME_RANGE_CLARIFICATION],
                    reason="Task collection needs an explicit time range.",
                )
            }
        return None

    async def _assess(self, state: IntentState) -> dict:
        inputs = self._model_inputs(state)
        task_context_instruction = TASK_USER_CONTEXT_INSTRUCTION if "task_user_context" in inputs else ""
        request = ModelRequest(
            role="intent",
            system_instruction=INTENT_SYSTEM_INSTRUCTION + task_context_instruction,
            task_instruction=INTENT_TASK_INSTRUCTION,
            input_data=inputs,
            output_schema=Assessment.model_json_schema(),
            timeout_seconds=INTENT_STAGE_TIMEOUT_SECONDS,
        )
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.timeout_seconds
        assessment = await self._validated(request, Assessment)
        memory = state.get("memory_context") or {}
        clarity = state.get("clarity")
        external_research = bool(clarity and clarity.external_information_needed)
        if isinstance(assessment.decision, Ready) and (
            external_research or any(memory.get(layer) for layer in ("m1", "m2", "details"))
        ):
            assessment = await self._review_draft(
                replace(
                    request,
                    role="intent_goal_review",
                    task_instruction=GOAL_REVIEW_INSTRUCTION,
                    input_data={**inputs, "draft": assessment.model_dump(mode="json")},
                    timeout_seconds=max(0, deadline - loop.time()),
                    output_schema=DraftReview.model_json_schema(),
                ),
                request, assessment, deadline,
            )
            self.observer.emit("intent.evidence_coverage", data={
                "stage": "goal", "coverage": assessment.decision.goal.evidence_coverage
                if isinstance(assessment.decision, Ready) else [],
            })
        return {"decision": assessment.decision}

    @staticmethod
    def _route(state: IntentState) -> Literal["clarify", "build_goal", "finish_reply"]:
        decision = state["decision"]
        if isinstance(decision, Clarification):
            return "clarify"
        return "finish_reply" if isinstance(decision, Reply) else "build_goal"

    @staticmethod
    def _clarify(state: IntentState) -> dict:
        session = state["session"]
        items = list(session.clarification_items)
        clarity = state.get("clarity")
        identified = {q.text: q.question_id for q in clarity.questions if q.question_id} if clarity else {}
        for text in dict.fromkeys(state["decision"].questions):
            question_id = identified.get(text)
            if question_id:
                items = [item.model_copy(update={"text": text})
                         if item.question_id == question_id else item for item in items]
                continue
            if not any(item.text == text and item.status == "pending" for item in items):
                items.append(ClarificationItem(
                    question_id=f"q{len(items) + 1}", text=text, asked_after=len(session.messages),
                ))
        requested = tuple(item.question_id for text in state["decision"].questions for item in items
                          if item.status == "pending" and item.text == text)
        session = session.model_copy(update={
            "clarification_items": tuple(items), "displayed_question_ids": requested[:3],
        })
        questions = session.questions
        messages = (
            *session.messages,
            Message(role="assistant", content="\n".join(questions)),
        )
        return {
            "session": session.model_copy(update={"messages": messages})
        }

    @staticmethod
    def _build_goal(state: IntentState) -> dict:
        session = state["session"]
        if session.questions:
            raise ValueError("UNRESOLVED_QUESTIONS_BLOCK_EXECUTION")
        decision = state["decision"]
        draft = decision.goal
        selected, task_user_context = IntentRecognizer._turn_messages_and_context(session)
        context = {
            "timezone": session.timezone,
            "time_context": session.time_context(),
            "response_instruction": RESPONSE_INSTRUCTION,
            "execution_instruction": GOAL_CONTEXT_INSTRUCTION + (
                TASK_USER_CONTEXT_INSTRUCTION if task_user_context else ""
            ),
            "input_routing": session.routing.model_dump(mode="json"),
            "constraints": draft.constraints,
            "supporting_facts": draft.supporting_facts,
            "evidence_coverage": [use.model_dump(mode="json") for use in draft.evidence_coverage],
            "user_context": session.user_context,
            "conversation": [m.model_dump(mode="json") for m in selected],
            **task_user_context,
            "clarification_items": [item.model_dump(mode="json")
                                    for item in session.clarification_items],
        }
        if state.get("memory_context") is not None:
            context["memory"] = state["memory_context"]
        clarity = state.get("clarity")
        if clarity and clarity.external_information_needed:
            context["information_to_verify"] = clarity.external_information_needed
        if draft.delivery_scope == "lookup":
            context["delivery_scope"] = "lookup"
        goal = GoalSpec(
            request_id=session.request_id,
            objective=draft.objective,
            success_criteria=[
                {"id": f"criterion_{index}", "description": description}
                for index, description in enumerate(draft.success_criteria, start=1)
            ],
            inputs=draft.inputs,
            input_schema=draft.input_schema,
            output_schema=draft.output_schema,
            context=context,
        )
        return {"session": session.model_copy(update={"goal": goal})}
