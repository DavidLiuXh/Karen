"""Task addressing and contextual follow-up routing shared by CLI and Weixin."""

import os
import sqlite3
from datetime import UTC, datetime, timedelta

from dynamic_graph.models.client import ModelCallError

from ..context.contracts import decision_excerpt
from ..intent.ownership import MAX_HISTORY_ALTERNATIVES, project_task_ownership, waiting_quote_matches
from ..intent.recognizer import InputRouting, Message, UnassignedRoutingCandidate
from ..message import messages
from .addressing import task_reference_ids
from .exact_save import ExactSave, exact_save
from .historical import (
    history_reference,
    implicit_task_evidence,
    implicit_topic_cues,
    matching_answers,
)
from .history_recall import (
    completed_evidence,
    lookup_terms,
    merge_ownership_candidates,
    select_exchange_portfolio,
)
from .ownership import Ownership, adjudicate, recall_exchanges, recall_short_exchanges, search_for
from .ownership_decision import Candidate, decide
from .storage import TaskStorageError
from .waiting_recall import select_waiting


class TaskInteraction:
    def __init__(self, manager, session, *, allow_reminders=False, routing_agent=None, shared_tasks=False):
        self.manager, self.session = manager, session
        self.allow_reminders = allow_reminders
        self.routing_agent = routing_agent
        self.shared_tasks = shared_tasks
        self.historical_pending = False
        self.focus = None
        self.explicit_focus = False
        self.pending = None
        self.submitted_source = None
        self.submitted_task_id = None
        self.conversation = session.new_request()
        self._direct_replies = []
        self._latest_direct_reply = None
        self.conversation_turn = None
        self.conversation_state = None

    async def _answer_conversation(self, agent, session, text, routing, received_at):
        try:
            turn = await agent.answer_conversation(session, text, routing=routing, received_at=received_at)
        except (ModelCallError, ValueError, TimeoutError):
            self.conversation_state = "failed"
            return messages.CONVERSATION_ANSWER_FAILED
        answer = turn.response or "\n".join(turn.session.questions)
        self.conversation = turn.session.next_turn()
        if answer and (not self.conversation.messages or self.conversation.messages[-1].role != "assistant"):
            self.conversation = self.conversation.model_copy(update={
                "messages": (*self.conversation.messages, Message(role="assistant", content=answer)),
            })
        # Bound the separate chat context; do not accumulate task state.
        self.conversation = self.conversation.model_copy(update={"messages": self.conversation.messages[-12:]})
        self.conversation_turn = turn
        if turn.response is not None:
            self._latest_direct_reply = turn.response
            self._direct_replies = [*self._direct_replies[-5:], (text, turn.response)]
        self.conversation_state = "completed" if turn.response is not None else "waiting"
        self.focus = None
        return answer

    def _choose_history(self, text, received_at, source, choices, *, limit=MAX_HISTORY_ALTERNATIVES):
        self.pending = (text.strip(), received_at, source)
        self.historical_pending = True
        lines = []
        for row in choices[:limit]:
            title = " ".join("".join(c if c.isprintable() else " " for c in row["title"]).split())[:65]
            lines.append(f"/use {row['task_id']}  {title}")
        if len(choices) > limit:
            lines.append(messages.TASK_HISTORY_MORE_CHOICES)
        return "\n".join([messages.TASK_HISTORY_CHOOSE if lines else messages.TASK_HISTORY_NOT_FOUND, *lines])

    async def _recover_history(self, agent, text, received_at, source, *, recent_reply=None,
                               compare_only=False, grounded=False):
        ref = history_reference(text)
        if (self.shared_tasks or self.manager.store is None or self.pending is not None
                or self.explicit_focus or (compare_only and (not ref or not ref.strong))):
            return None
        classify_history = getattr(getattr(agent, "intent", None),
                                   "classify_ownership" if grounded else "classify_history", None)
        eligible = ref is None and (grounded or self.focus is None) and callable(classify_history)
        mode = os.getenv("KAREN_TASK_OWNERSHIP", "shadow").strip().lower() if eligible else "off"
        cues = implicit_topic_cues(text) if eligible and mode != "on" else {}
        search = search_for(text) if eligible and mode in ("shadow", "on") else None
        if (ref is None and not cues and not (search and (search.cues or search.subject))
                and not (eligible and (self.focus is not None or (grounded and 4 <= len(text.strip()) <= 192)))):
            return None
        if ref is not None and recent_reply is not None and (
            not ref.strong or ref.matches("\n".join(
                [*(m.content for m in self.conversation.messages[-2:]), recent_reply],
            ), "")
        ):
            return None
        # Verify storage scope before reading titles or opening task sessions.
        # A local miss adds no model call.
        try:
            terms = lookup_terms(text, cues, search, ref, grounded=grounded or bool(ref and ref.strong))
            rows = self.manager.historical_candidates(
                self.session, source, received_at - timedelta(days=30),
                **({"evidence_terms": terms} if terms and any(terms) else {}),
            )
            if rows == ():  # No verified channel scope.
                return None
            found, similar, implicit, proposed, short = [], [], [], [], []
            current = self.focus
            for row in rows:
                task = self.manager.tasks.get(row["task_id"])
                if (task is None or task.closed or task.save_failed
                        or (task.state != "completed" and not (
                            ref is None and grounded and task.state == "failed"
                            and "evidence_answer" in row.keys()
                        ))):
                    continue
                if task.runner is not None and not task.runner.done():
                    continue
                cached = self.manager.session_for(task)
                if (cached.user_context.get("project_id") != self.session.user_context.get("project_id")
                        or cached.user_context.get("reply_channel") != self.session.user_context.get("reply_channel")):
                    continue
                if ref is None:
                    evidence_session = completed_evidence(cached, row) if task.state == "failed" else cached
                    if evidence_session is None:
                        continue
                    if grounded:
                        score, evidence = recall_short_exchanges(text, evidence_session)
                        if evidence:
                            short.append((score, row, task, cached, evidence))
                    if cues:
                        score, evidence = implicit_task_evidence(cues, evidence_session, query=text)
                        if evidence:
                            implicit.append((score, row, task, cached, evidence))
                    if search is not None and (search.cues or search.subject):
                        score, evidence = recall_exchanges(search, evidence_session)
                        if evidence:
                            proposed.append((score, row, task, cached, evidence))
                    continue
                anchors = matching_answers(ref, cached, row["title"])
                if anchors:
                    found.append((row, task, cached, anchors))
                elif ref.near(row["title"]):
                    similar.append(row)
            if ref is None:
                if mode == "shadow":
                    def ids(records):
                        return [
                            {"task_id": r["task_id"], "answer_indices": [e["answer_index"] for e in evidence]}
                            for _, r, _, _, evidence in sorted(records, key=lambda x: -x[0])[:MAX_HISTORY_ALTERNATIVES]
                        ]
                    if implicit or proposed:
                        self.manager.observer.emit("task.history_ownership_shadow", data={
                            "legacy": ids(implicit), "proposed": ids(proposed),
                        })
                active = proposed if mode == "on" else implicit
                if grounded:
                    active = merge_ownership_candidates(active, short, text)
                if grounded and current is not None:
                    focused = self.manager.tasks.get(current)
                    if focused is None or focused.closed or focused.state != "completed" or focused.save_failed:
                        return None
                    cached = self.manager.session_for(focused)
                    if any(cached.user_context.get(k) != self.session.user_context.get(k)
                           for k in ("project_id", "reply_channel")):
                        return None
                    projected = project_task_ownership(cached.messages, text)
                    indices = projected.candidate_answer_indices
                    if not indices:
                        return None
                    # Keep the latest result for implicit references, but compare
                    # both recall lanes for the other two bounded evidence slots.
                    projected_pairs = [
                        {"answer_index": i, "question": projected.messages[i-1]["content"],
                         "answer": projected.messages[i]["content"]} for i in sorted(set(indices))
                        if projected.messages[i-1]["role"] == "user"
                    ]
                    historical_pairs = next((e for _, row, _, _, e in active
                                             if row["task_id"] == current), [])
                    evidence = select_exchange_portfolio(
                        projected_pairs, historical_pairs, text, required=(indices[-1],),
                    )
                    if not evidence:
                        return None
                    score = next((score for score, row, *_ in active if row["task_id"] == current), 0)
                    active = [(score, {"task_id": current, "turn_no": focused.turn_count,
                                       "title": focused.title}, focused, cached, evidence),
                              *(r for r in active if r[1]["task_id"] != current)]
                if not active:
                    return None
                return await self._select_history_owner(
                    classify_history, text, received_at, source, active,
                    grounded=grounded, focus_snapshot=current, recent_reply=recent_reply,
                )
            if len(found) > 1:
                return self._choose_history(text, received_at, source, [row for row, *_ in found])
            if not found:
                if similar and not ref.strong and not compare_only:
                    return self._choose_history(text, received_at, source, similar)
                if ref.strong and ref.explicit_past and not compare_only:
                    return self._choose_history(text, received_at, source, [])
                return None
            row, old_task, old_session, anchors = found[0]
            # If the current focus supplied the only literal match, keep the
            # existing classifier decision rather than treating it as a recovery.
            if row["task_id"] == current:
                return None
            decision = await agent.intent.classify(old_session, text)
            if self.pending is not None:
                return messages.TASK_SELECT_PENDING
            if self.focus != current:
                return self._choose_history(text, received_at, source, [])
            if (decision.task_relation != "continue" or decision.task_answer_index not in anchors
                    or decision.handling == "cancel"):
                return self._choose_history(text, received_at, source, [row])
            if (old_task.closed or old_task.state != "completed" or old_task.turn_count != row["turn_no"]
                    or self.manager.session_for(old_task) is not old_session):
                return self._choose_history(text, received_at, source, [])
            self.manager.observer.emit("task.history_owner_selected", data={
                "task_id": old_task.task_id, "answer_index": decision.task_answer_index,
            })
            return self.accept(text, received_at=received_at, source=source, routing=decision,
                               historical_task_id=old_task.task_id)
        except (ModelCallError, OSError, sqlite3.Error, TaskStorageError, ValueError, TimeoutError):
            return self._choose_history(text, received_at, source, []) if grounded or (ref and ref.strong) else None

    def _waiting_selection(self, text):
        snapshots = []
        for task in self.manager.tasks.values():
            if task.state != "waiting" or task.closed:
                continue
            session = self.manager.session_for(task)
            if any(session.user_context.get(key) != self.session.user_context.get(key)
                   for key in ("project_id", "reply_channel")):
                continue
            snapshots.append((task, session, task.turn_count))
        return select_waiting(text, snapshots)

    async def _select_history_owner(self, classify, text, received_at, source, implicit, *,
                                    grounded=False, focus_snapshot=None, recent_reply=None, waiting_selection=None):
        ranked = sorted(implicit, key=lambda record: (
            not (grounded and record[1]["task_id"] == focus_snapshot), -record[0],
        ))
        # The focused comparison is additional context, not a replacement
        # for one of the independently retrieved alternatives.
        capacity = MAX_HISTORY_ALTERNATIVES + int(
            grounded and bool(ranked) and ranked[0][1]["task_id"] == focus_snapshot
        )
        displayed = ranked[:capacity]
        slate = [{"choice": i, "title": decision_excerpt(row["title"], 256), "exchanges": evidence}
                 for i, (_, row, _, _, evidence) in enumerate(displayed, start=1)]
        # Completed tasks are only one possible interpretation. Keep the last
        # free chat and existing clarification paths eligible without mixing
        # another project's pending task answers into this request.
        waiting, waiting_candidates = (waiting_selection if waiting_selection is not None
                                       else self._waiting_selection(text))
        options = {"focused_choice": next(
            (entry["choice"] for entry, (_, row, *_) in zip(slate, displayed, strict=True)
             if row["task_id"] == focus_snapshot), None,
        )} if grounded else {}
        # A free-chat answer is a conversational anchor only while it is
        # actually the latest direct reply. Do not let stale free chat compete
        # with a more recent task result.
        recent = self.conversation.messages if recent_reply is not None else ()
        decision = await classify(text, slate, recent, waiting, **options)
        if self.pending is not None:
            return messages.TASK_SELECT_PENDING
        if self.focus != focus_snapshot or (grounded and self.explicit_focus):
            return self._choose_history(text, received_at, source, [])
        candidates = [row for _, row, *_ in (displayed if grounded else ranked)]
        if grounded:
            result = decide(decision, text, [
                Candidate(row["task_id"], score, tuple(evidence), session.messages)
                for score, row, _, session, evidence in displayed
            ])
            waiting_row = None
            connection = decision.waiting_connection
            if connection is not None and 1 <= connection.choice <= len(waiting_candidates):
                other, cached, turn_count = waiting_candidates[connection.choice - 1]
                if (not other.closed and other.state == "waiting" and other.turn_count == turn_count
                        and self.manager.session_for(other) is cached
                        and connection.input_quote in text
                        and waiting_quote_matches(connection.question_quote, waiting[connection.choice - 1]["questions"])):
                    waiting_row = {"task_id": other.task_id, "title": other.title}
            if connection is not None and waiting_row is None:
                return self._choose_history(text, received_at, source, candidates)
            if result.outcome == "attach" and waiting_row is not None:
                # Both a completed result and a pending question have concrete
                # independent evidence. Let the existing choice flow resolve it.
                candidates = [displayed[result.slot][1], waiting_row]
                result = Ownership("clarify", "waiting_competitor")
            elif result.outcome == "clarify" and waiting_row is not None:
                candidates = [*candidates, waiting_row]
            elif result.outcome == "independent" and waiting_row is not None:
                if result.reason == "ambiguous":
                    candidates = [*candidates, waiting_row]
                    result = Ownership("clarify", "waiting_competitor")
                elif result.reason == "not_supported":
                    candidates = [waiting_row]
                    result = Ownership("clarify", "waiting_connection_confirmed")
            if result.outcome == "attach":
                _, row, task, session, _ = displayed[result.slot]
                if (task.state == "failed" and not task.closed and not task.save_failed
                        and task.turn_count == row["turn_no"]
                        and self.manager.session_for(task) is session):
                    # Completed history can be evidence for a failed task without
                    # implying permission to continue that task automatically.
                    candidates = [row]
                    result = Ownership("clarify", "failed_task_requires_selection")
            self.manager.observer.emit("task.ownership_decision", data={
                "outcome": result.outcome, "basis": result.reason, "focus": focus_snapshot,
                "shown_task_ids": [r[1]["task_id"] for r in displayed],
                "unshown_candidate_count": len(ranked) - len(displayed),
                "nominated_choice": decision.history_owner,
                "task_id": displayed[result.slot][1]["task_id"] if result.slot is not None else None,
                "answer_indices": result.answer_indices,
            })
        else:
            hidden_score = max((r[0] for r in ranked[len(displayed):]), default=None)
            result = adjudicate(decision, [(score, {e["answer_index"] for e in evidence})
                                           for score, _, _, _, evidence in displayed], hidden_score)
        if result.outcome == "clarify":
            choice = self._choose_history(text, received_at, source, candidates, limit=capacity + int(grounded and waiting_row is not None))
            if result.reason == "failed_task_requires_selection":
                return choice + "\n" + messages.TASK_HISTORY_FAILED_TURN
            return choice
        if result.outcome == "independent":
            if decision.discussion_review:
                self.manager.observer.emit("task.discussion_review", data={"shown_candidates": len(displayed)})
            if (displayed and not decision.discussion_review and result.reason == "not_supported" and decision.task_relation == "new"
                    and decision.recent_followup == "none"
                    and (decision.history_rejected_choice not in range(1, len(displayed) + 1)
                         or decision.history_rejection not in ("different_object", "different_scope"))):
                self.manager.observer.emit("task.history_owner_needs_evidence", data={
                    "shown_candidates": len(displayed), "reason": decision.history_rejection or "missing_rejection",
                })
                return self._choose_history(text, received_at, source, candidates, limit=capacity)
            self.manager.observer.emit("task.history_owner_unmatched", data={
                "shown_candidates": len(displayed), "reason": result.reason,
                "rejected_choice": decision.history_rejected_choice, "rejection": decision.history_rejection,
            })
            if result.reason == "not_supported":
                # The historical decision also completed normal input routing.
                # Only validated no-owner decisions can be reused.
                routing = UnassignedRoutingCandidate.model_validate(decision.model_dump(exclude={
                    "history_owner", "history_ambiguous", "history_answer_indices", "history_basis", "history_rejected_choice", "history_rejection", "history_connections", "waiting_connection",
                }))
                if routing.discussion_review:
                    routing._discussion_sources = tuple(
                        {"task_id": row["task_id"], "title": candidate["title"], "exchanges": candidate["exchanges"]}
                        for candidate, (_, row, _, _, _) in zip(slate, displayed, strict=True)
                    )
                return routing
            return self._choose_history(text, received_at, source, candidates, limit=capacity) if grounded else None
        _, row, task, session, _ = displayed[result.slot]
        indices = result.answer_indices
        if (task.closed or task.state != "completed" or task.turn_count != row["turn_no"]
                or self.manager.session_for(task) is not session):
            return self._choose_history(text, received_at, source, [])
        routing = InputRouting.model_validate(decision.model_dump(exclude={
            "history_owner", "history_ambiguous", "history_answer_indices", "history_basis", "history_rejected_choice", "history_rejection", "history_connections", "waiting_connection", "recent_followup",
        }))
        routing._task_answer_index = indices[0]
        routing._historical_answer_indices = indices
        self.manager.observer.emit("task.history_owner_selected", data={
            "task_id": task.task_id, "answer_indices": indices, "method": "implicit",
            "basis": result.reason,
        })
        return self.accept(text, received_at=received_at, source=source, routing=routing,
                           historical_task_id=task.task_id)

    def _list_waiting_replies(self):
        lines = []
        for task in self.manager.tasks.values():
            if task.closed or task.state != "waiting":
                continue
            lines.append(messages.TASK_LIST_ITEM.format(
                task_id=task.task_id, state=messages.TASK_STATE_LABELS["waiting"], title=task.title,
            ))
            session = task.session
            if session is None and self.manager.store is not None:
                try:
                    # A listing must not load a session into the live task or change focus.
                    session = self.manager.store.session(task.task_id)
                except (OSError, sqlite3.Error, TaskStorageError, ValueError):
                    continue
            if session is not None:
                lines.extend(messages.TASK_WAITING_QUESTION.format(question=question)
                             for question in session.questions)
        return "\n".join(lines) or messages.TASK_WAITING_EMPTY

    async def accept_input(self, text, *, received_at=None, source=None):
        """Resolve ordinary follow-ups before admitting work to a task."""
        self.submitted_source = None
        self.submitted_task_id = None
        self.conversation_turn = None
        self.conversation_state = None
        if text.split(maxsplit=1)[:1] == ["/waiting"]:
            return self.accept(text)
        received_at = received_at or datetime.now(UTC)
        agent = self.routing_agent or self.manager.agent
        chat_available = callable(getattr(agent, "answer_conversation", None))
        routing = None
        unaddressed = (
            text.strip() and not text.lstrip().startswith("/")
            and self.pending is None and not task_reference_ids(text)
        )
        latest_direct, self._latest_direct_reply = self._latest_direct_reply, None
        if unaddressed and callable(getattr(agent, "supports_exact_save", None)):
            task = self.manager.tasks.get(self.focus) if self.focus is not None else None
            latest = latest_direct if task is None else None
            prior = list(self._direct_replies) if task is None else []
            if task is not None and not task.closed and task.state == "completed":
                if task.turn is not None and task.turn.result is None:
                    latest = task.turn.response
                prior = [(round.text, round.event.turn.response) for round in task.turns
                         if round.event.state == "completed" and round.event.turn is not None
                         and round.event.turn.result is None and round.event.turn.response is not None]
            if task is not None and task.state != "completed":
                prior = []
            if latest is not None or prior:
                save = exact_save(text, latest=latest, prior=prior)
                if save is not None and agent.supports_exact_save():
                    return self.accept(text, received_at=received_at, source=source, routing=save)
        recovered = None
        grounded = (
            unaddressed and self.manager.store is not None and not self.shared_tasks
            and not self.explicit_focus and history_reference(text) is None
            and os.getenv("KAREN_OWNERSHIP_DECISION", "off").strip().lower() == "on"
            and callable(getattr(getattr(agent, "intent", None), "classify_ownership", None))
        )
        if grounded and (self.focus is None or (
            self.focus in self.manager.tasks and self.manager.tasks[self.focus].state == "completed"
            and not self.manager.tasks[self.focus].closed
        )):
            recovered = await self._recover_history(
                agent, text, received_at, source, recent_reply=latest_direct, grounded=True,
            )
            if recovered is None and self.focus is None and self.pending is None:
                try:
                    waiting_selection = self._waiting_selection(text)
                    if waiting_selection[0]:
                        recovered = await self._select_history_owner(
                            agent.intent.classify_ownership, text, received_at, source, [],
                            grounded=True, recent_reply=latest_direct,
                            waiting_selection=waiting_selection,
                        )
                except (ModelCallError, OSError, sqlite3.Error, TaskStorageError, ValueError, TimeoutError):
                    return self._choose_history(text, received_at, source, [])
            if isinstance(recovered, UnassignedRoutingCandidate):
                self.focus = None
            elif recovered is not None:
                return recovered
        if unaddressed and self.focus is not None and not self.explicit_focus:
            task = self.manager.tasks[self.focus]
            competing_reply = task.state == "waiting" and any(
                other.task_id != task.task_id and other.state == "waiting" and not other.closed
                for other in self.manager.tasks.values()
            )
            if task.closed or competing_reply:
                self.focus = None
            elif task.state not in {"waiting", "interrupted", "waiting_approval"}:
                try:
                    session = self.manager.session_for(task)
                except TaskStorageError:
                    return messages.TASK_STORAGE_UNAVAILABLE
                if task.state in {"queued", "running"}:
                    session = session.model_copy(update={"messages": (
                        *session.messages, Message(role="user", content=task.current_input),
                    )})
                try:
                    routing = await (self.routing_agent or self.manager.agent).intent.classify(session, text)
                except (ModelCallError, ValueError, TimeoutError):
                    if self.pending is not None:
                        return messages.TASK_SELECT_PENDING
                    self.pending = (text.strip(), received_at, source)
                    return messages.TASK_ROUTING_FAILED
                recovered = await self._recover_history(
                    agent, text, received_at, source, compare_only=routing.task_relation != "new",
                )
                if recovered is not None:
                    return recovered
                if routing.task_relation == "new":
                    if chat_available and routing.conversation_answer:
                        return await self._answer_conversation(agent, self.session.new_request(), text, routing, received_at)
                    return self.accept("/new " + text, received_at=received_at, source=source, routing=routing)
        if unaddressed and self.focus is None:
            if recovered is None and not grounded:
                recovered = await self._recover_history(
                    agent, text, received_at, source, recent_reply=latest_direct,
                )
            reuse = isinstance(recovered, UnassignedRoutingCandidate)
            if reuse and recovered.discussion_review and chat_available:
                return await self._answer_conversation(agent, self.conversation, text, recovered, received_at)
            if recovered is not None and not reuse:
                return recovered
            waiting = [
                task for task in self.manager.tasks.values()
                if task.state == "waiting" and not task.closed
            ]
            if waiting:
                try:
                    summaries, _ = self._waiting_selection(text) if not reuse else ([], [])
                    if not reuse and not summaries:
                        waiting = []
                    if reuse or (summaries and all(task["questions"] for task in summaries)):
                        # Preserve the ownerless classifier's existing Python
                        # interface; the grounded wire representation is a list.
                        summaries = [{**item, "questions": tuple(item["questions"])} for item in summaries]
                        pair = self.conversation.messages[-2:] if chat_available and latest_direct else ()
                        options = {"recent_conversation": pair} if len(pair) == 2 else {}
                        classify_ownerless = getattr(agent.intent, "classify_ownerless", agent.intent.classify)
                        classified = recovered if reuse else await classify_ownerless(
                            self.session, text, waiting_tasks=summaries, **options,
                        )
                        if (
                            self.pending is None and self.focus is None
                            and classified.task_relation == "new"
                        ):
                            if classified.discussion_review and chat_available:
                                return await self._answer_conversation(agent, self.conversation, text, classified, received_at)
                            if isinstance(classified, UnassignedRoutingCandidate):
                                followup = classified.recent_followup
                                raw = classified.model_dump(exclude={"recent_followup"})
                                if followup != "none" and options:
                                    # Continue the chat evidence, not a waiting task. The
                                    # lookup itself gets its own task and keeps raw input.
                                    raw["task_relation"] = "continue"
                                    routed = InputRouting.model_validate(raw)
                                    recent = self.conversation.model_copy(update={"messages": pair})
                                    if followup == "answer":
                                        return await self._answer_conversation(
                                            agent, recent, text, routed, received_at,
                                        )
                                    response = self.accept(
                                        "/new " + text, received_at=received_at, source=source,
                                        routing=routed, conversation=recent,
                                    )
                                    if self.submitted_task_id is None:
                                        self.pending = (text.strip(), received_at, source)
                                        return response + "\n" + messages.TASK_SELECT_OWNER
                                    return response
                                classified = InputRouting.model_validate(raw)
                            if chat_available and classified.conversation_answer:
                                return await self._answer_conversation(
                                    agent, self.session.new_request(), text, classified, received_at,
                                )
                            self.pending = (text.strip(), received_at, source)
                            response = self.accept("/new", routing=classified)
                            if self.pending is not None:
                                return response + "\n" + messages.TASK_SELECT_OWNER
                            return response
                except (ModelCallError, TaskStorageError, ValueError, TimeoutError):
                    # The conservative path retains the input for explicit addressing.
                    pass
            if waiting:
                if self.pending is not None:
                    return messages.TASK_SELECT_PENDING
                # Keep this input ownerless even if focus changed during classification.
                self.pending = (text.strip(), received_at, source)
                return messages.TASK_SELECT_OWNER
            if reuse:
                raw = recovered.model_dump(exclude={"recent_followup"})
                if recovered.task_relation != "new":
                    self.pending = (text.strip(), received_at, source)
                    return messages.TASK_SELECT_OWNER
                pair = self.conversation.messages[-2:] if chat_available and latest_direct else ()
                if recovered.recent_followup != "none" and len(pair) == 2:
                    raw["task_relation"] = "continue"
                    routing = InputRouting.model_validate(raw)
                    recent = self.conversation.model_copy(update={"messages": pair})
                    if recovered.recent_followup == "answer":
                        return await self._answer_conversation(agent, recent, text, routing, received_at)
                    return self.accept(text, received_at=received_at, source=source, routing=routing, conversation=recent)
                routing = InputRouting.model_validate(raw)
                if chat_available and routing.conversation_answer:
                    return await self._answer_conversation(
                        agent, self.session.new_request(), text, routing, received_at,
                    )
                return self.accept(text, received_at=received_at, source=source, routing=routing)
        if unaddressed and self.focus is None and chat_available:
            try:
                options = ({"allow_text_rewrite": True}
                           if latest_direct is not None
                           and getattr(agent.intent, "text_fast_path", "off") != "off" else {})
                classify_ownerless = getattr(agent.intent, "classify_ownerless", agent.intent.classify)
                routing = await classify_ownerless(self.conversation, text, **options)
            except (ModelCallError, ValueError, TimeoutError):
                # Preserve the established task path and its raw-input failure handling.
                routing = None
            if routing is not None and (routing.conversation_answer or routing.discussion_review):
                return await self._answer_conversation(agent, self.conversation, text, routing, received_at)
            if routing is not None and routing.task_relation == "continue":
                return self.accept(
                    text, received_at=received_at, source=source, routing=routing, conversation=self.conversation,
                )
        return self.accept(text, received_at=received_at, source=source, routing=routing)

    def accept(self, text, *, received_at=None, source=None, routing=None, conversation=None,
               historical_task_id=None):
        self.submitted_source = None
        self.submitted_task_id = None
        text = text.strip()
        if not text:
            return messages.TASK_INPUT_REJECTED.format(code="EMPTY_TASK_INPUT")
        parts = text.split(maxsplit=1)
        command = parts[0]
        rest = parts[1] if len(parts) == 2 else ""
        if command in {"/approve", "/deny"}:
            if len(rest.split()) != 1:
                return messages.TASK_APPROVAL_USAGE.format(command=command)
            approved = command == "/approve"
            try:
                accepted = self.manager.decide_approval(
                    rest, approved=approved, source=source,
                )
            except (OSError, sqlite3.Error, TaskStorageError):
                return messages.TASK_STORAGE_UNAVAILABLE
            if not accepted:
                return messages.TASK_APPROVAL_MISSING
            if approved:
                self.submitted_source = source
                return messages.TASK_APPROVAL_ACCEPTED.format(approval_id=rest)
            return messages.TASK_APPROVAL_DENIED.format(approval_id=rest)
        if command == "/workflow":
            args = rest.split()
            if len(args) != 2 or args[0] != "extract":
                return messages.WORKFLOW_EXTRACT_USAGE
            task = self.manager.tasks.get(args[1])
            if task is None:
                return messages.TASK_UNKNOWN
            if task.restored_execution:
                return messages.WORKFLOW_EXTRACT_RESTORED
            if task.state != "completed" or task.turn is None:
                return messages.WORKFLOW_EXTRACT_NO_RUN
            receipt = self.manager.agent.extract_workflow(task.turn)
            if receipt.get("reason") == "unavailable":
                return messages.WORKFLOW_EXTRACT_UNAVAILABLE
            if receipt.get("reason") == "not_completed":
                return messages.WORKFLOW_EXTRACT_NO_RUN
            if not receipt["accepted"]:
                return messages.WORKFLOW_EXTRACT_REJECTED.format(reason=receipt["reason"])
            return messages.WORKFLOW_EXTRACT_QUEUED.format(job_id=receipt["job_id"])
        if command == "/waiting":
            return messages.TASK_WAITING_USAGE if rest else self._list_waiting_replies()
        if command == "/tasks":
            if rest not in {"", "列表", "list"}:
                return messages.TASK_LIST_USAGE
            return (
                "\n".join(
                    messages.TASK_LIST_ITEM.format(task_id=t.task_id, state=messages.TASK_CLOSED_LABEL if t.closed else messages.TASK_STATE_LABELS[t.state], title=t.title)
                    for t in self.manager.tasks.values()
                )
                or messages.TASK_LIST_EMPTY
            )
        if command == "/task":
            if self.manager.store is None:
                return messages.TASK_HISTORY_UNAVAILABLE
            if len(rest.split()) != 1:
                return messages.TASK_HISTORY_USAGE
            if rest not in self.manager.tasks:
                return messages.TASK_UNKNOWN
            try:
                return self.manager.history(rest)
            except (OSError, sqlite3.Error):
                return messages.TASK_STORAGE_UNAVAILABLE
        target = None
        consume_pending = False
        requeue_turn_id = None
        resume_run_id = None
        if command == "/use":
            if rest not in self.manager.tasks:
                return messages.TASK_UNKNOWN
            if self.pending is None:
                if self.manager.tasks[rest].closed:
                    return messages.TASK_NOT_WAITING
                self.focus = rest
                self.explicit_focus = True
                return messages.TASK_FOCUSED.format(task_id=rest)
            target = rest
            text, received_at, source = self.pending
            consume_pending = True
        elif command == "/finish":
            if rest not in self.manager.tasks:
                return messages.TASK_UNKNOWN
            try:
                self.manager.finish(rest)
            except TaskStorageError:
                return messages.TASK_STORAGE_UNAVAILABLE
            except ValueError:
                return messages.TASK_NOT_WAITING
            if self.focus == rest:
                self.focus = None
            return messages.TASK_FINISHED.format(task_id=rest)
        elif command == "/cancel":
            if rest not in self.manager.tasks:
                return messages.TASK_UNKNOWN
            try:
                self.manager.cancel(rest)
            except TaskStorageError:
                return messages.TASK_STORAGE_UNAVAILABLE
            if self.focus == rest:
                self.focus = None
            return messages.TASK_CANCEL_REQUESTED.format(task_id=rest)
        elif command == "/help":
            if self.manager.store is None:
                return messages.TASK_HELP
            return messages.TASK_HELP + messages.TASK_HISTORY_HELP + "\n" + messages.TASK_APPROVAL_HELP
        elif command == "/reply":
            args = rest.split(maxsplit=1)
            if not args:
                return messages.TASK_REPLY_USAGE
            target = args[0]
            task = self.manager.tasks.get(target)
            if task is None:
                return messages.TASK_UNKNOWN
            if task.state == "waiting_approval":
                return messages.TASK_APPROVAL_WAITING.format(task_id=target)
            if len(args) == 2:
                text = args[1]
            else:
                if task.closed or task.state in {"queued", "running"}:
                    return messages.TASK_NOT_WAITING
                try:
                    if task.state == "waiting":
                        questions = self.manager.session_for(task).questions
                        return messages.TASK_REPLY_QUESTIONS.format(
                            task_id=target, questions="\n".join(questions),
                        )
                    interrupted = self.manager.latest_interruption(target)
                except TaskStorageError:
                    return messages.TASK_STORAGE_UNAVAILABLE
                if interrupted is None:
                    return messages.TASK_REPLY_USAGE
                if interrupted["was_running"] and not interrupted["run_id"]:
                    lines = [messages.TASK_REPLY_INTERRUPTED.format(
                        task_id=target, text=interrupted["text"],
                    )]
                    if interrupted["run_id"]:
                        lines.append(messages.TASK_RESULT_RUN_REFERENCE.format(run_id=interrupted["run_id"]))
                    if interrupted["trace_id"]:
                        lines.append(messages.TASK_TRACE_REFERENCE.format(trace_id=interrupted["trace_id"]))
                    return "\n".join(lines)
                text = interrupted["text"]
                received_at = datetime.fromisoformat(interrupted["received_at"])
                requeue_turn_id = interrupted["turn_id"]
                if interrupted["was_running"]:
                    resume_run_id = interrupted["run_id"]
        elif command == "/new":
            if not rest and self.pending is not None:
                text, received_at, source = self.pending
                consume_pending = True
            else:
                text = rest
        else:
            task_ids = task_reference_ids(text) if not command.startswith("/") else set()
            if len(task_ids) > 1:
                return messages.TASK_REFERENCE_AMBIGUOUS
            if task_ids:
                target = next(iter(task_ids))
            elif self.pending is not None:
                return messages.TASK_SELECT_PENDING
            elif historical_task_id is not None:
                target = historical_task_id
            elif self.focus is not None:
                target = self.focus
            elif not isinstance(routing, ExactSave) and any(
                t.state == "waiting" and not t.closed for t in self.manager.tasks.values()
            ):
                self.pending = (text, received_at, source)
                return messages.TASK_SELECT_OWNER
        task = self.manager.tasks.get(target) if target is not None else None
        if task is not None and task.state == "waiting_approval":
            return messages.TASK_APPROVAL_WAITING.format(task_id=target)
        try:
            task = self.manager.submit(
                text, conversation if conversation is not None else self.session,
                task_id=target, received_at=received_at, source=source,
                routing=routing, requeue_turn_id=requeue_turn_id, resume_run_id=resume_run_id,
                **({"seed_conversation": True} if conversation is not None and target is None else {}),
                **({"allow_reminder": True} if self.allow_reminders and target is None else {}),
            )
        except KeyError:
            return messages.TASK_UNKNOWN
        except TaskStorageError:
            return messages.TASK_STORAGE_UNAVAILABLE
        except ValueError as exc:
            return (
                messages.TASK_NOT_WAITING
                if str(exc) == "TASK_NOT_WAITING"
                else messages.TASK_INPUT_REJECTED.format(code=str(exc))
            )
        if consume_pending:
            self.pending = None
            self.historical_pending = False
        self.focus = task.task_id
        self.explicit_focus = False
        self.submitted_source = source
        self.submitted_task_id = task.task_id
        return messages.TASK_ACCEPTED.format(task_id=task.task_id)
