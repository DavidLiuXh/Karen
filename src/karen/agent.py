"""Connect intent reception, selective context recall and task execution."""

import asyncio
import json
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from uuid import uuid4

from dynamic_graph import CancellationToken, DynamicGraphEngine, ExecutionPolicy, RunResult
from dynamic_graph.execution.errors import RunFailure
from dynamic_graph.execution.privacy import redact_sensitive

from .capabilities import all_capabilities_policy
from .context import ContextEvent, ContextMemory, RecallQuery, RecallResult
from .context.contracts import History, MemoryError, recall_decision_context
from .context.retrieval import fit_history_messages
from .context.todos import TODO_CAPTURE
from .intent import IntentRecognizer, IntentSession
from .message import messages
from .observability import Observer
from .observability.viewer import TraceStore
from .task.addressing import task_reference_ids
from .model.local_workers import reviewed_local_workers
from .task.direct_receipt import compile_direct_receipt
from .model.limitation_presentation import limitation_presentation_scope, finalize_presentation
from .task.exact_save import ExactSave, VERIFY, VERSION, WRITER, build_exact_save
from .task.resources import ExecutionResources
from .workflow import CompletedWorkflowRun, ReusableWorkflows, WorkflowRequest
from .workflow.daily_acceptance import reviewed_daily_day


@dataclass(frozen=True)
class TaskTurn:
    session: IntentSession
    result: RunResult | None = None
    memory_result: RecallResult | None = None
    memory_warnings: tuple[str, ...] = ()
    trace_id: str | None = None
    deliverables: tuple[dict, ...] = ()

    @property
    def response(self) -> str | None:
        return self.session.reply


class Karen:
    def __init__(
        self,
        *,
        intent: IntentRecognizer,
        engine: DynamicGraphEngine,
        memory: ContextMemory | None = None,
        observer: Observer | None = None,
        workflows: ReusableWorkflows | None = None,
        resources: ExecutionResources | None = None,
        snapshot_deliveries=None,
        recover_deliveries=None,
        link_run=None,
        approved_call=None,
        execution_workflow=None,
    ):
        self.intent = intent
        self.engine = engine
        self.memory = memory
        self.observer = observer or Observer()
        self.workflows = workflows
        self.resources = resources or ExecutionResources(self.observer)
        self.snapshot_deliveries = snapshot_deliveries
        self.recover_deliveries = recover_deliveries
        self.link_run = link_run
        self.approved_call = approved_call
        self.execution_workflow = execution_workflow
        self.schedule_reminder = None
        self.send_bound_weixin = None

    @asynccontextmanager
    async def _foreground(self):
        if self.memory is None:
            yield
        else:
            async with self.memory.foreground():
                yield

    def _capture(self, session, event_type, payload, warnings, *, occurred_at=None, raw_only=False):
        if self.memory is None:
            return None
        try:
            return self.memory.submit(
                ContextEvent(
                    conversation_id=session.conversation_id,
                    request_id=session.request_id,
                    timezone=session.timezone,
                    project_id=session.user_context.get("project_id"),
                    event_type=event_type,
                    payload=payload,
                    **({"occurred_at": occurred_at} if occurred_at else {}),
                ),
                deferred=not raw_only,
                raw_only=raw_only
            )
        except MemoryError as exc:
            warnings.append(str(exc))
            return None

    def record_response(
        self, session: IntentSession, text: str, *, trace_id: str | None = None
    ) -> tuple[str, ...]:
        """Capture the response actually displayed by a UI, without coupling formatters."""
        warnings = []
        with self.observer.span(
            "response.displayed",
            trace_id=trace_id,
            conversation_id=session.conversation_id,
            request_id=session.request_id,
        ):
            self.observer.emit("response", data={"text": text})
            # Direct replies were captured with the request. Retain the rendered
            # execution response in m3 without extracting the same result again.
            if session.reply is None:
                self._capture(session, "assistant_message", {"content": text}, warnings, raw_only=True)
        return tuple(warnings)

    def finish_memory_request(self, session, *, raw_only=False):
        if self.memory is not None:
            if raw_only:
                self.memory.finish_request(session.conversation_id, session.request_id, raw_only=True)
            else:
                self.memory.finish_request(session.conversation_id, session.request_id)

    async def _recorded_task_history(
        self, session, user_input, *, task_ids, search_quotes=False, bound_task_id=None
    ):
        if self.observer.root_dir is None:
            return None
        user_messages = [user_input]
        if bound_task_id is None:
            user_messages.extend(m.content for m in reversed(session.messages) if m.role == "user")
        ids = task_ids
        if not ids:
            for text in user_messages[1:]:
                ids = task_reference_ids(text)
                if ids:
                    break
        excerpts = []
        if len(ids) > 1:
            return None
        if not ids and search_quotes:
            for text in user_messages:
                excerpts = [
                    next(part for part in match if part)
                    for match in re.findall(r'“([^”]+)”|「([^」]+)」|"([^"]+)"', text)
                ]
                if excerpts:
                    break
        if not ids and not excerpts and not bound_task_id:
            return None
        try:
            lookup = TraceStore(self.observer.root_dir).task_execution
            archived = None
            if ids or excerpts:
                archived = await asyncio.to_thread(lookup, next(iter(ids), None), excerpts=excerpts)
                if archived is not None:
                    archived["match_reason"] = "task_id" if ids else "quoted_request"
                if ids:
                    return archived
            if archived is None and bound_task_id:
                archived = await asyncio.to_thread(lookup, bound_task_id, prefer_completed=True)
                if archived is not None:
                    archived["match_reason"] = "bound_task"
            return archived
        except OSError:
            return None

    async def answer_conversation(self, session, text, *, routing, received_at):
        if not (routing.conversation_answer or routing.discussion_review) or session.questions or session.bound_workflow_id:
            raise ValueError("NOT_A_CONVERSATION_QUESTION")
        return await self.advance(session, text, routing=routing, received_at=received_at)

    def supports_exact_save(self):
        return callable(getattr(self.engine, "run_graph", None)) and {
            (WRITER, VERSION), (VERIFY, VERSION),
        } <= {(cap.name, cap.version) for cap in self.engine.list_capabilities() if cap.kind == "tool"}

    def _execution_policy(self, *, exact_save=False, workflow_tools=False):
        policy = all_capabilities_policy(self.engine)
        verify = f"{VERIFY}@{VERSION}"
        if exact_save:
            writer = f"{WRITER}@{VERSION}"
            policy.allowed_tools = [tool for tool in policy.allowed_tools if tool in {writer, verify}]
            policy.allowed_side_effect_tools = [
                tool for tool in policy.allowed_side_effect_tools if tool == writer
            ]
        else:
            # Internal verifier contracts need not inflate the general planner prompt.
            private_tools = {verify}
            if not workflow_tools:
                private_tools.update({
                    "github.render_daily_trending@1.0.0", "file.verify_html@1.0.0",
                    "file.verify_html@1.1.0",
                })
            policy.allowed_tools = [tool for tool in policy.allowed_tools if tool not in private_tools]
        return policy

    async def advance(
        self,
        session: IntentSession,
        user_input: str,
        *,
        policy: ExecutionPolicy | None = None,
        cancellation_token: CancellationToken | None = None,
        received_at: datetime | None = None,
        continue_task: bool = False,
        routing=None,
        task_id: str | None = None,
        turn_id: str | None = None,
        capture_todo: bool = False,
        allow_reminder: bool = False,
    ) -> TaskTurn:
        previous_goal = session.goal
        previous_run_id = session.completed_run_id
        if session.completed:
            session = session.next_turn() if continue_task else session.new_request()
        from .intent.recognizer import Message

        Message(role="user", content=user_input)
        input_payload = {"content": user_input}
        if capture_todo:
            input_payload[TODO_CAPTURE] = True
        received_at = received_at or datetime.now(UTC)
        if received_at.tzinfo is None or received_at.utcoffset() is None:
            raise ValueError("received_at must be timezone-aware")
        received_at = received_at.astimezone(UTC)
        if session.reference_time_utc is None:
            session = session.model_copy(update={"reference_time_utc": received_at})
        trace_id = uuid4().hex
        with self.observer.span(
            "input", trace_id=trace_id, conversation_id=session.conversation_id,
            task_id=task_id, turn_id=turn_id or uuid4().hex
        ) as input_outcome:
            self.observer.emit(
                "input.received", data={"text": user_input, "timezone": session.timezone}
            )
            async with self._foreground():
                keep_open = False
                raw_only_memory = False
                try:
                    if session.bound_workflow_id is not None:
                        with self.observer.span("turn", request_id=session.request_id) as outcome:
                            turn, routine_success = await self._advance_bound_workflow(
                                session, user_input, policy, cancellation_token, trace_id,
                                task_id, turn_id,
                            )
                            raw_only_memory = routine_success and not capture_todo
                            outcome["outcome"] = turn.result.execution_status
                            input_outcome.update(outcome)
                            return turn
                    if isinstance(routing, ExactSave):
                        with self.observer.span("turn", request_id=session.request_id) as outcome:
                            goal, graph = build_exact_save(routing, session.request_id)
                            session = session.model_copy(update={
                                "goal": goal, "messages": (*session.messages, Message(role="user", content=user_input)),
                            })
                            warnings = []
                            self._capture(session, "user_message", input_payload, warnings, occurred_at=received_at)
                            self.observer.emit("task.exact_save", data={"source_bytes": len(routing.body.encode("utf-8"))})
                            self._capture(session, "goal_created", goal.model_dump(mode="json"), warnings)
                            result, deliveries = await self._run_goal(
                                session, policy, cancellation_token, task_id, turn_id, trace_id,
                                graph_spec=graph,
                            )
                            outcome["outcome"] = result.execution_status
                            input_outcome.update(outcome)
                            return self._completed_turn(
                                session, result, None, warnings, trace_id, deliveries, allow_workflow_extract=False,
                            )
                    try:
                        routing = routing or await self.intent.classify(session, user_input)
                    except BaseException:
                        # Even a failed classifier must not discard the user's raw input.
                        with self.observer.span("turn", request_id=session.request_id):
                            self.observer.emit(
                                "turn.input", data={"text": user_input, "timezone": session.timezone}
                            )
                            self._capture(
                                session,
                                "user_message",
                                input_payload,
                                [],
                                occurred_at=received_at,
                            )
                            raise
                    if continue_task and routing.task_relation != "continue":
                        self.observer.emit(
                            "task.routing_bound",
                            data={
                                "request_id": session.request_id,
                                "model_relation": routing.task_relation,
                                "effective_relation": "continue",
                                "reason": "explicit_task_assignment",
                            },
                        )
                        routing = routing.model_copy(update={"task_relation": "continue"})
                    prepared = self.intent.prepare_session(session, routing, received_at=received_at)
                    if prepared.request_id != session.request_id and session.questions:
                        self.finish_memory_request(session)
                    session = prepared
                    with self.observer.span("turn", request_id=session.request_id) as outcome:
                        self.observer.emit(
                            "turn.input",
                            data={
                                "text": user_input,
                                "timezone": session.timezone,
                                "time_context": session.time_context(),
                                "clarification_round": sum(
                                    m.role == "assistant" for m in session.messages
                                ),
                            },
                        )
                        reminder = (
                            allow_reminder and routing.schedule_reminder
                            and self.schedule_reminder is not None
                        )
                        weixin_message = (
                            routing.weixin_message.strip()
                            if routing.weixin_message and getattr(self.intent, "bound_weixin_delivery", False)
                            else ""
                        )
                        direct_weixin = bool(weixin_message) and (
                            weixin_message in user_input or any(
                                m.role == "user" and weixin_message in m.content for m in session.messages
                            )
                        )
                        if reminder or direct_weixin:
                            if continue_task and session.messages:
                                self.finish_memory_request(session)
                                session = session.model_copy(update={"request_id": uuid4().hex})
                            warnings = []
                            self._capture(
                                session, "user_message", {"content": user_input}, warnings,
                                occurred_at=received_at, raw_only=True,
                            )
                            if direct_weixin:
                                if self.send_bound_weixin is None:
                                    reply = messages.WEIXIN_DIRECT_DISABLED
                                elif self.send_bound_weixin(turn_id or session.request_id, weixin_message):
                                    reply = messages.WEIXIN_DIRECT_QUEUED
                                else:
                                    reply = messages.WEIXIN_DIRECT_NO_CONTEXT
                                session = session.model_copy(update={"clarification_items": ()})
                            else:
                                reply = await self.schedule_reminder(
                                    user_input, received_at, request_id=session.request_id,
                                )
                            session = session.model_copy(update={
                                "reply": reply, "messages": (
                                    *session.messages, Message(role="user", content=user_input),
                                    Message(role="assistant", content=reply),
                                ),
                            })
                            outcome["outcome"] = "replied"
                            input_outcome.update(outcome)
                            return TaskTurn(session, memory_warnings=tuple(warnings), trace_id=trace_id)
                        turn = await self._advance_turn(
                            session,
                            user_input,
                            policy,
                            cancellation_token,
                            trace_id,
                            received_at,
                            bound_task_id=task_id if continue_task else None,
                            previous_goal=previous_goal,
                            previous_run_id=previous_run_id,
                            input_payload=input_payload,
                            task_id=task_id,
                            turn_id=turn_id,
                        )
                        if turn.result is not None:
                            outcome["outcome"] = turn.result.execution_status
                            if (
                                turn.result.execution_status == "COMPLETED"
                                and not turn.result.output_complete
                            ):
                                outcome["outcome"] = "INCOMPLETE"
                        elif routing.handling == "cancel":
                            outcome["outcome"] = "CANCELLED"
                        elif turn.response is not None:
                            outcome["outcome"] = "replied"
                        else:
                            outcome["outcome"] = "needs_clarification"
                        keep_open = outcome["outcome"] == "needs_clarification"
                        input_outcome.update(outcome)
                        return turn
                finally:
                    if not keep_open:
                        self.finish_memory_request(session, raw_only=raw_only_memory)

    async def _advance_bound_workflow(
        self, session, text, policy, cancellation_token, trace_id, task_id, turn_id,
    ):
        from .intent.recognizer import Message

        warnings = []
        self.observer.emit("turn.input", data={"text": text, "timezone": session.timezone})
        self._capture(session, "user_message", {"content": text}, warnings,
                      occurred_at=session.reference_time_utc)
        if self.workflows is None:
            raise RunFailure("BOUND_WORKFLOW_UNAVAILABLE", "Workflow service is unavailable")
        policy = policy or self._execution_policy(workflow_tools=True)
        request = WorkflowRequest(
            text=text, request_id=session.request_id, conversation_id=session.conversation_id,
            received_at=session.reference_time_utc, timezone=session.timezone, policy=policy,
            capabilities=[f"{c.name}@{c.version}" for c in self.engine.list_capabilities()],
        )
        try:
            workflow = await self.workflows.bind(session.bound_workflow_id, request)
        except (ValueError, OSError, TimeoutError) as exc:
            raise RunFailure("BOUND_WORKFLOW_UNAVAILABLE", str(exc)) from exc
        # A bound workflow is the scheduler's generated input, rather than a
        # new user interaction. Only an exact, reviewed routine with a fresh
        # request can opt out of derived memory; unknown workflows and ordinary
        # manual requests keep the normal extraction policy.
        routine = (
            not session.messages and session.goal is None and session.reply is None
            and not session.questions and not session.workflow_pending
            and os.getenv("KAREN_ROUTINE_WORKFLOW_MEMORY", "raw_only").lower() == "raw_only"
            and reviewed_daily_day(workflow.goal, workflow.graph_spec) is not None
        )
        session = session.model_copy(update={
            "goal": workflow.goal, "bound_workflow_id": None,
            "messages": (*session.messages, Message(role="user", content=text)),
        })
        self._capture(session, "goal_created", session.goal.model_dump(mode="json"), warnings)
        result, deliveries = await self._run_goal(
            session, policy, cancellation_token, task_id, turn_id, trace_id, workflow,
        )
        turn = self._completed_turn(session, result, None, warnings, trace_id, deliveries, workflow)
        # Decide at successful completion, after all events have been captured.
        # Failures, approvals and interruptions keep the original memory path.
        return turn, bool(routine and result.execution_status == "COMPLETED" and result.output_complete)

    async def _advance_turn(
        self,
        session,
        user_input,
        policy,
        cancellation_token,
        trace_id,
        received_at,
        *,
        input_payload,
        bound_task_id=None,
        previous_goal=None,
        previous_run_id=None,
        task_id=None,
        turn_id=None,
    ):
        warnings, recalled = [], None
        receipt = self._capture(
            session, "user_message", input_payload, warnings,
            occurred_at=received_at,
        )
        selected = session.routing.task_answer_index
        refers_to_older_exchange = selected is not None and selected < len(session.messages) - 1
        if (
            self.workflows is not None
            and not refers_to_older_exchange
            and previous_goal is not None
            and (previous_run_id or previous_goal.context.get("workflow") or previous_goal.request_id)
        ):
            self.workflows.review_feedback(
                workflow=previous_goal.context.get("workflow"),
                objective=previous_goal.objective,
                text=user_input,
                source_run_id=previous_run_id,
                source_event_id=receipt.event_id if receipt else None,
                request_id=session.request_id,
                source_request_id=previous_goal.request_id,
            )
        archived = None
        bound_delivery = None
        task_ids = task_reference_ids(user_input)
        assess = session.routing.handling == "assess"
        # A newer delivery is not evidence about a selected older result.
        # Explicit task references still use the existing history lookup.
        bound_task_for_lookup = None if refers_to_older_exchange else bound_task_id
        resolve_explicit = bool(task_ids) and (
            assess or ("question" in session.routing.input_types and not session.routing.capability_question)
        )
        if resolve_explicit or (bound_task_for_lookup and assess):
            archived = await self._recorded_task_history(
                session, user_input, task_ids=task_ids, bound_task_id=bound_task_for_lookup,
            )
            if archived is not None and archived["match_reason"] == "bound_task":
                bound_delivery = {
                    "objective": archived["goal"]["objective"][:2000],
                    "delivered_files": archived["goal"].get("delivered_files", [])[:32],
                    "execution_status": archived["goal"].get("execution_status"),
                }
        if self.memory is not None and not (
            session.routing.capability_question or session.routing.conversation_answer
        ) and (
            session.routing.handling == "assess" or "question" in session.routing.input_types
        ):
            recalled = await self.memory.recall(
                RecallQuery(
                    text=user_input,
                    timezone=session.timezone,
                    current_time_utc=session.reference_time_utc,
                    conversation_id=session.conversation_id,
                    request_id=session.request_id,
                    exclude_event_ids=[receipt.event_id] if receipt else [],
                    current_task_messages=[m.model_dump(mode="json") for m in session.messages],
                    project_id=session.user_context.get("project_id"),
                    bound_delivery=bound_delivery,
                    discussion_review=session.routing.discussion_review,
                )
            )
        if session.routing.discussion_review:
            # Reuse normal memory access, but never make a goal or dispatch a tool.
            session = await self.intent.advance(
                session, user_input, routing=session.routing,
                memory_context=recalled.context() if recalled is not None else None,
            )
            self._capture(session, "assistant_message", {"content": session.reply}, warnings)
            return TaskTurn(
                session, memory_result=recalled, memory_warnings=tuple(warnings), trace_id=trace_id,
            )
        unresolved_task_reference = False
        if assess or resolve_explicit:
            requires_history = bool(recalled and recalled.coverage.get("requires_history"))
            if assess and not task_ids and (not bound_task_id or requires_history):
                archived = await self._recorded_task_history(
                    session, user_input, task_ids=task_ids,
                    search_quotes=requires_history, bound_task_id=bound_task_for_lookup,
                )
            if archived is not None:
                files = archived["goal"].get("delivered_files")
                if archived["match_reason"] == "bound_task" and files and self.recover_deliveries:
                    recovered = self.recover_deliveries(bound_task_id, archived["run_id"], files)
                    archived["goal"]["delivered_files"] = [recovered.get(path, path) for path in files]
                    if recovered:
                        archived["goal"]["recovered_from_snapshot"] = recovered
                source = {
                    key: archived[key] for key in ("request_id", "task_id", "run_id", "occurred_at")
                }
                messages = [{
                    **source,
                    "role": "assistant",
                    "content": json.dumps(archived["goal"], ensure_ascii=False),
                    "truncated": False,
                }]
                for message in archived["conversation"]:
                    if (
                        isinstance(message, dict)
                        and message.get("role") in {"user", "assistant"}
                        and isinstance(message.get("content"), str)
                    ):
                        messages.append({
                            **source,
                            "role": message["role"],
                            "content": message["content"],
                            "truncated": False,
                        })
                bounded = fit_history_messages(messages, 48 * 1024, query=user_input)
                history = History(
                    status="selected",
                    reason="execution_record_" + archived["match_reason"],
                    complete=len(bounded) == len(messages) and not any(m["truncated"] for m in bounded),
                    messages=bounded,
                )
                recalled = (recalled or RecallResult(status="ok")).model_copy(
                    update={"history": history, "related_request_ids": [archived["request_id"]]}
                )
                self.observer.emit("memory.history." + archived["match_reason"], data={
                    key: archived[key] for key in ("task_id", "request_id", "run_id")
                })
            elif task_ids:
                unresolved_task_reference = True
                recalled = recalled or RecallResult(status="unavailable")
                recalled = recalled.model_copy(update={
                    "history": History(
                        status="ambiguous" if len(task_ids) > 1 else "unavailable",
                        reason="explicit_task_reference_unresolved",
                        complete=False,
                    ),
                    "related_request_ids": [],
                    "coverage": {**recalled.coverage, "requires_history": True},
                })
        memory_context = recalled.context() if recalled is not None else None
        kwargs = {"memory_context": memory_context} if memory_context is not None else {}
        workflow = None
        uses_bound_delivery_only = (
            archived is not None and archived["match_reason"] == "bound_task"
            and recalled is not None
            and recalled.coverage.get("dialogue_dependency") == "current_task"
            and recalled.coverage.get("recall_needed") is False
        )
        if (
            self.workflows is not None
            and not unresolved_task_reference
            and (not uses_bound_delivery_only or session.workflow_pending is not None)
            and session.routing.handling == "assess"
            and (
                (
                    session.routing.task_relation == "new"
                    and set(session.routing.input_types) & {"task_request", "question"}
                )
                or session.workflow_pending is not None
            )
            and (not session.questions or session.workflow_pending is not None)
        ):
            from .intent.recognizer import ClarificationItem, Message

            workflow = await self.workflows.resolve(
                WorkflowRequest(
                    text=user_input,
                    request_id=session.request_id,
                    conversation_id=session.conversation_id,
                    received_at=session.reference_time_utc or received_at,
                    timezone=session.timezone,
                    policy=policy or self._execution_policy(workflow_tools=True),
                    capabilities=[f"{c.name}@{c.version}" for c in self.engine.list_capabilities()],
                    memory_context=recall_decision_context(memory_context) if memory_context is not None else {},
                    pending=session.workflow_pending,
                    standalone=(
                        bound_task_id is None and not session.messages and not task_ids
                        and session.routing.task_relation == "new"
                        and session.routing.input_types == ["task_request"]
                    ),
                )
            )
            if workflow.status == "needs_parameters":
                session = session.model_copy(
                    update={
                        "messages": (*session.messages, Message(role="user", content=user_input)),
                        "workflow_pending": {
                            "workflow_id": workflow.workflow_id,
                            "version": workflow.version,
                            "parameters": workflow.parameters,
                        },
                        "clarification_items": tuple(
                            ClarificationItem(
                                question_id=f"workflow_{index}",
                                text=text,
                                status="pending",
                                asked_after=len(session.messages),
                            )
                            for index, text in enumerate(workflow.questions)
                        ),
                        "displayed_question_ids": (),
                    }
                )
                self._capture(
                    session,
                    "assistant_message",
                    {"content": "\n".join(session.questions)},
                    warnings,
                )
                return TaskTurn(
                    session,
                    memory_result=recalled,
                    memory_warnings=tuple(warnings),
                    trace_id=trace_id,
                )
            if workflow.status == "matched":
                session = session.model_copy(
                    update={
                        "goal": workflow.goal,
                        "workflow_pending": None,
                        "clarification_items": (),
                        "messages": (*session.messages, Message(role="user", content=user_input)),
                    }
                )
            elif session.workflow_pending is not None:
                session = session.model_copy(update={"workflow_pending": None})
        if (
            recalled is not None
            and not unresolved_task_reference
            and session.goal is None
            and session.routing.handling == "assess"
            and session.routing.task_relation == "new"
            and "question" in session.routing.input_types
            and set(session.routing.input_types) <= {"question", "task_request"}
            and (recalled.m2 or recalled.details)
        ):
            refined = await self.intent.classify(
                session, user_input, memory_context=recall_decision_context(memory_context),
            )
            session = session.model_copy(
                update={
                    "routing": session.routing.model_copy(
                        update={
                            "input_types": refined.input_types,
                            "handling": refined.handling,
                            "reason": refined.reason,
                        }
                    )
                }
            )
            self.observer.emit("intent.routing_refined", data={"routing": session.routing})
        if workflow is None or workflow.status != "matched":
            session = await self.intent.advance(
                session, user_input, routing=session.routing, **kwargs
            )
        if session.goal is None:
            if session.reply is not None:
                self._capture(session, "assistant_message", {"content": session.reply}, warnings)
                if session.routing.handling == "cancel":
                    self.observer.emit("task.cancelled", data={"scope": "pending_clarification"})
                return TaskTurn(
                    session,
                    memory_result=recalled,
                    memory_warnings=tuple(warnings),
                    trace_id=trace_id,
                )
            self._capture(
                session,
                "assistant_message",
                {"content": "\n".join(session.questions)},
                warnings,
            )
            return TaskTurn(
                session,
                memory_result=recalled,
                memory_warnings=tuple(warnings),
                trace_id=trace_id,
            )
        self._capture(session, "goal_created", session.goal.model_dump(mode="json"), warnings)
        result, deliveries = await self._run_goal(
            session, policy, cancellation_token, task_id, turn_id, trace_id, workflow,
        )
        return self._completed_turn(session, result, recalled, warnings, trace_id, deliveries, workflow)

    def _approval_options(self, task_id, turn_id):
        if self.approved_call is None:
            return {}
        if not task_id or not turn_id:
            raise RunFailure("APPROVAL_TASK_REQUIRED", "Tool approval requires a durable task", phase="reception")
        from dynamic_graph import ToolDispatch

        def check(*, run_id, node_id, attempt, tool, read_only, inputs):
            resolved, summary = self.resources.approval_input(tool, read_only, inputs)
            if summary is not None:
                binding = json.dumps(
                    [task_id, turn_id, run_id, node_id, attempt, tool, inputs, resolved],
                    ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                )
                approval_id = sha256(binding.encode("utf-8")).hexdigest()[:32]
                if not self.approved_call(turn_id, approval_id):
                    return {
                        "approval_id": approval_id, "tool": tool, "node_id": node_id,
                        "summary": redact_sensitive(summary, self.engine.config.sensitive_values),
                    }
            return ToolDispatch(inputs=resolved)

        return {"tool_approval": check}

    async def _run_goal(
        self, session, policy, cancellation_token, task_id, turn_id, trace_id, workflow=None, *, graph_spec=None,
    ):
        if policy is None:
            policy = self._execution_policy(exact_save=graph_spec is not None, workflow_tools=workflow is not None)
        if (graph_spec is None and (workflow is None or workflow.status != "matched") and callable(getattr(self.engine, "run_graph", None))):
            graph_spec = compile_direct_receipt(session.goal, self.engine.list_capabilities(), policy)
            if graph_spec is not None:
                self.observer.emit("execution.direct_receipt", data={"capability": session.goal.context["direct_receipt_capability"]})
        recovery = self._approval_options(task_id, turn_id)
        if self.link_run is not None and task_id and turn_id and callable(getattr(self.engine, "resume", None)):
            def link(run_id):
                workflow_ref = (
                    {"workflow": (workflow.workflow_id, workflow.version)}
                    if workflow is not None and workflow.status == "matched" and self.execution_workflow is not None
                    else {}
                )
                self.link_run(task_id, turn_id, run_id, session, trace_id, **workflow_ref)
            recovery["on_run_started"] = link
        async with self.resources.run(self.engine.list_capabilities()):
            with self.observer.span("execution"), limitation_presentation_scope(session.goal) as presentation:
                self.observer.emit(
                    "execution.started",
                    data={
                        "goal": session.goal,
                        "policy": policy,
                        "runs_dir": str(self.engine.config.runs_dir),
                    },
                )
                if workflow is not None and workflow.status == "matched":
                    with self.observer.span("workflow.execution"), reviewed_local_workers(
                        session.goal, workflow.graph_spec, self.observer
                    ):
                        result = await self.engine.run_graph(
                            goal=session.goal,
                            graph_spec=workflow.graph_spec,
                            policy=policy,
                            cancellation_token=cancellation_token,
                            **recovery,
                        )
                    self._record_workflow_outcome(session, result, (workflow.workflow_id, workflow.version))
                elif graph_spec is not None:
                    result = await self.engine.run_graph(
                        goal=session.goal, graph_spec=graph_spec, policy=policy,
                        cancellation_token=cancellation_token, **recovery,
                    )
                else:
                    result = await self.engine.run(
                        goal=session.goal, policy=policy, cancellation_token=cancellation_token,
                        **recovery,
                    )
                result = finalize_presentation(result, presentation)
                deliveries = self._execution_result(result, task_id, turn_id)
        return result, deliveries

    async def resume_execution(self, session, *, run_id, task_id, turn_id, cancellation_token):
        resume = getattr(self.engine, "resume", None)
        if not callable(resume):
            raise RunFailure("RESUME_UNAVAILABLE", "Execution engine does not support checkpoints")
        trace_id = uuid4().hex
        with self.observer.span("turn", trace_id=trace_id, task_id=task_id, turn_id=turn_id,
                                conversation_id=session.conversation_id, request_id=session.request_id):
            with self.observer.span("execution"), limitation_presentation_scope(session.goal) as presentation:
                async with self.resources.run(self.engine.list_capabilities()):
                    exact_save = bool(session.goal and session.goal.context.get("exact_reply_save") is True)
                    self.observer.emit("execution.resuming_checkpoint", data={"run_id": run_id})
                    result = await resume(
                        run_id=run_id, policy=all_capabilities_policy(self.engine),
                        cancellation_token=cancellation_token,
                        **self._approval_options(task_id, turn_id),
                    )
                    result = finalize_presentation(result, presentation)
                    deliveries = self._execution_result(result, task_id, turn_id)
                workflow = self.execution_workflow(turn_id) if self.execution_workflow is not None else None
                self._record_workflow_outcome(session, result, workflow)
                turn = self._completed_turn(
                    session, result, None, [], trace_id, deliveries, None, matched_workflow=bool(workflow),
                    allow_workflow_extract=not exact_save,
                )
                self.finish_memory_request(session)
                return turn

    def _execution_result(self, result, task_id, turn_id):
        if result.execution_status == "AWAITING_APPROVAL":
            self.observer.emit("execution.waiting_approval", data={"run_id": result.run_id})
            return ()
        self.observer.emit(
            "execution.result",
            status="ok"
            if result.execution_status == "COMPLETED" and result.output_complete
            else "failed",
            data={
                "run_id": result.run_id,
                "execution_status": result.execution_status,
                "output_complete": result.output_complete,
                "outputs": result.outputs,
                "diagnostics": result.diagnostics,
                "node_records": result.node_records,
                "recording": result.recording,
                "usage": result.usage,
                "business_acceptance": "not_evaluated",
            },
        )
        if self.snapshot_deliveries is not None and task_id and turn_id:
            return self.snapshot_deliveries(task_id, turn_id, result)
        return ()

    def _record_workflow_outcome(
        self, session: IntentSession, result: RunResult, workflow: tuple[str, int] | list[str | int] | None,
    ) -> None:
        if not workflow or self.workflows is None or result.execution_status == "AWAITING_APPROVAL":
            return
        workflow_id, version = workflow
        self.workflows.record_outcome(
            workflow_id=workflow_id, version=version, result=result, request_id=session.request_id,
        )

    def _completed_turn(
        self, session, result, recalled, warnings, trace_id, deliveries, workflow=None, *,
        matched_workflow=False, allow_workflow_extract=True,
    ):
        if result.execution_status == "AWAITING_APPROVAL":
            return TaskTurn(session, result, recalled, tuple(warnings), trace_id)
        public_result = result.model_dump(
            mode="json",
            include={
                "run_id",
                "request_id",
                "parent_run_id",
                "execution_status",
                "phase",
                "outputs",
                "output_complete",
                "artifacts",
                "diagnostics",
                "recording",
            },
        )
        self._capture(session, "task_result", public_result, warnings)
        if (
            allow_workflow_extract and self.workflows is not None
            and not (matched_workflow or (workflow and workflow.status == "matched"))
        ):
            self.workflows.submit(
                CompletedWorkflowRun(
                    text=next(
                        (m.content for m in session.messages if m.role == "user"), session.goal.objective
                    ),
                    messages=[m.model_dump(mode="json") for m in session.messages],
                    goal=session.goal,
                    result=result,
                    source_trace_id=trace_id,
                )
            )
        session = session.model_copy(
            update={
                "completed_run_id": result.run_id
                if result.execution_status == "COMPLETED" and result.output_complete
                else None
            }
        )
        return TaskTurn(session, result, recalled, tuple(warnings), trace_id, deliveries)

    def extract_workflow(self, turn: TaskTurn):
        session = turn.session
        if self.workflows is None:
            return {"accepted": False, "reason": "unavailable"}
        if (session.goal is None or turn.result is None
                or session.completed_run_id != turn.result.run_id):
            return {"accepted": False, "reason": "not_completed"}
        return self.workflows.submit(
            CompletedWorkflowRun(
                text=next((m.content for m in session.messages if m.role == "user"),
                          session.goal.objective),
                messages=[m.model_dump(mode="json") for m in session.messages],
                goal=session.goal,
                result=turn.result,
                source_trace_id=turn.trace_id or "",
            )
        )
