"""Task addressing and contextual follow-up routing shared by CLI and Weixin."""

import sqlite3
from datetime import UTC, datetime

from dynamic_graph.models.client import ModelCallError

from ..intent.recognizer import Message
from ..message import messages
from .addressing import task_reference_ids
from .exact_save import ExactSave, exact_save
from .storage import TaskStorageError

MAX_UNASSIGNED_WAITING_TASKS = 8


class TaskInteraction:
    def __init__(self, manager, session, *, allow_reminders=False, routing_agent=None):
        self.manager, self.session = manager, session
        self.allow_reminders = allow_reminders
        self.routing_agent = routing_agent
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

    async def accept_input(self, text, *, received_at=None, source=None):
        """Resolve ordinary follow-ups before admitting work to a task."""
        self.submitted_source = None
        self.submitted_task_id = None
        self.conversation_turn = None
        self.conversation_state = None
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
                if routing.task_relation == "new":
                    if chat_available and routing.conversation_answer:
                        return await self._answer_conversation(agent, self.session.new_request(), text, routing, received_at)
                    return self.accept("/new " + text, received_at=received_at, source=source, routing=routing)
        if unaddressed and self.focus is None:
            waiting = [
                task for task in self.manager.tasks.values()
                if task.state == "waiting" and not task.closed
            ]
            if 0 < len(waiting) <= MAX_UNASSIGNED_WAITING_TASKS:
                try:
                    summaries = [
                        {"title": task.title, "questions": self.manager.session_for(task).questions}
                        for task in waiting
                    ]
                    if all(task["questions"] for task in summaries):
                        classified = await (self.routing_agent or self.manager.agent).intent.classify(
                            self.session, text, waiting_tasks=summaries,
                        )
                        if (
                            self.pending is None and self.focus is None
                            and classified.task_relation == "new"
                        ):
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
        if unaddressed and self.focus is None and chat_available:
            try:
                options = ({"allow_text_rewrite": True}
                           if latest_direct is not None
                           and getattr(agent.intent, "text_fast_path", "off") != "off" else {})
                routing = await agent.intent.classify(self.conversation, text, **options)
            except (ModelCallError, ValueError, TimeoutError):
                # Preserve the established task path and its raw-input failure handling.
                routing = None
            if routing is not None and routing.conversation_answer:
                return await self._answer_conversation(agent, self.conversation, text, routing, received_at)
            if routing is not None and routing.task_relation == "continue":
                return self.accept(
                    text, received_at=received_at, source=source, routing=routing, conversation=self.conversation,
                )
        return self.accept(text, received_at=received_at, source=source, routing=routing)

    def accept(self, text, *, received_at=None, source=None, routing=None, conversation=None):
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
        self.focus = task.task_id
        self.explicit_focus = False
        self.submitted_source = source
        self.submitted_task_id = task.task_id
        return messages.TASK_ACCEPTED.format(task_id=task.task_id)
