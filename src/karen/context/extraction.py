"""Extract, verify, then atomically apply source-backed memory changes."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import date, datetime
from typing import TypedDict
from zoneinfo import ZoneInfo

from dynamic_graph.models.client import (
    ModelCallError,
    ModelClient,
    ModelRequest,
    expanded_output_budget,
)
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from . import prompts as prompt_text
from .contracts import (
    BatchExtraction,
    Extraction,
    FactCandidate,
    PersistenceError,
    Scope,
    StoredMemory,
    Verification,
    utcnow,
)
from .prompts import EXTRACT, MEMORY_SYSTEM, PROMPT_VERSION, REPAIR, VERIFY
from .storage import Storage, digest, encode, pointer_value, stable_id
from .todos import (
    TodoBatchExtraction,
    TodoExtraction,
    TodoStore,
    captures_todos,
    preserve_relative_summary_dates,
    quote_offset,
)

EXTRACTION_WINDOW = 12
PREFERENCE_HISTORY_LIMIT = 8


def direct_fact_evidence(event, sources):
    return event.event_type in {"user_message", "task_result"} and any(
        source.event_id == event.event_id and source.source_role in {"user", "tool"}
        for source in sources
    )


class ExtractionState(TypedDict, total=False):
    event_id: str
    extraction: Extraction
    verification: Verification
    allowed_events: dict
    preference_history: dict
    existing: dict[str, StoredMemory]
    revision: int
    model_info: dict


class MemoryValidationError(ValueError):
    def __init__(self, code, **details):
        super().__init__(code)
        self.feedback = {"code": code, **details}


class Extractor:
    def __init__(self, storage: Storage, model: ModelClient, background_ready, io, embed, observer):
        self.storage = storage
        self.model = model
        self.background_ready = background_ready
        self.io = io
        self.embed = embed
        self.observer = observer
        graph = StateGraph(ExtractionState)
        graph.add_node(
            "extract",
            observer.node(
                "memory.extract",
                self.extract,
                lambda r: {"extraction": r["extraction"], "model_info": r["model_info"]},
            ),
        )
        graph.add_node(
            "verify",
            observer.node(
                "memory.verify",
                self.verify,
                lambda r: {
                    "verification": r["verification"],
                    "revision": r["revision"],
                    "model_info": r["model_info"],
                },
            ),
        )
        graph.add_node("commit", observer.node("memory.commit", self.commit, lambda r: r))
        graph.add_edge(START, "extract")
        graph.add_edge("extract", "verify")
        graph.add_edge("verify", "commit")
        graph.add_edge("commit", END)
        self.graph = graph.compile()

    async def call(self, role, instruction, inputs, schema, *, validate=None):
        await self.background_ready()
        request = ModelRequest(
            role=role,
            system_instruction=MEMORY_SYSTEM,
            task_instruction=instruction,
            input_data=inputs,
            output_schema=schema.model_json_schema(),
            max_output_tokens=8192,
            timeout_seconds=30,
        )
        deadline = asyncio.get_running_loop().time() + request.timeout_seconds
        async with asyncio.timeout(request.timeout_seconds):
            for attempt in range(2):
                payload = None
                repair_instruction = REPAIR
                truncated = False
                try:
                    await self.background_ready()
                    response = await self.model.generate(
                        replace(
                            request,
                            timeout_seconds=max(0, deadline - asyncio.get_running_loop().time()),
                        )
                    )
                    payload = response.payload
                    result = schema.model_validate(payload)
                    if validate is not None:
                        result = await validate(result)
                    return result, response.response_metadata.get("model")
                except ModelCallError as error:
                    if error.code not in {"MODEL_RESPONSE_INVALID", "MODEL_RESPONSE_TRUNCATED"}:
                        raise
                    if attempt:
                        # Content repair is exhausted. Do not rerun the identical
                        # extraction job as though this were a transport outage.
                        raise ModelCallError(error.code, "Memory content repair exhausted",
                            usage=error.usage, provider_request_id=error.provider_request_id,
                            details=error.details) from error
                    if error.code == "MODEL_RESPONSE_TRUNCATED":
                        truncated = True
                        repair_instruction += prompt_text.TRUNCATION_REPAIR
                        expanded = expanded_output_budget(request.max_output_tokens, self.model)
                        if expanded <= request.max_output_tokens:
                            raise ModelCallError(
                                error.code, "Memory output budget cannot expand",
                                usage=error.usage, provider_request_id=error.provider_request_id,
                                details=error.details,
                            ) from error
                        self.observer.emit(
                            "model.output_budget_expanded",
                            data={"model_role": request.role,
                                  "previous_budget": request.max_output_tokens,
                                  "max_output_tokens": expanded, "next_attempt": 2},
                        )
                        request = replace(request, max_output_tokens=expanded)
                    payload = error.raw_response
                    feedback = {"code": error.code}
                    if error.details.get("json_syntax"):
                        feedback["json_syntax"] = error.details["json_syntax"]
                except ValidationError as error:
                    if attempt:
                        raise ModelCallError("MODEL_RESPONSE_INVALID",
                            "Memory schema repair exhausted",
                            details={"validation": [{"path": list(e["loc"]), "type": e["type"]}
                                     for e in error.errors(include_input=False, include_url=False)]},
                        ) from error
                    feedback = [
                        {"path": list(e["loc"]), "type": e["type"]}
                        for e in error.errors(include_input=False, include_url=False)
                    ]
                except ValueError as error:
                    if payload is None:
                        raise
                    # validate callbacks emit contract codes, never provider exception text.
                    feedback = getattr(error, "feedback", {"code": str(error)})
                    if role == "memory_verify":
                        repair_instruction += prompt_text.VERIFICATION_EVIDENCE_REPAIR
                    if attempt:
                        raise ModelCallError("MODEL_RESPONSE_INVALID",
                            "Memory evidence repair exhausted", details={"validation": feedback},
                        ) from error
                repair_inputs = dict(inputs)
                # Only the new event is extracted. On content failure, reduce
                # preceding locating context instead of resubmitting twelve full
                # events and a potentially huge failed response. Source validation
                # still checks original persisted events; no partial output is accepted.
                if role == "memory_extract" and len(inputs.get("events", [])) > 4:
                    new_id = inputs["new_event_id"]
                    earlier = [e for e in inputs["events"] if e["event_id"] != new_id]
                    current = [e for e in inputs["events"] if e["event_id"] == new_id]
                    repair_inputs["events"] = [*earlier[-3:], *current]
                if truncated:
                    repair_inputs["previous_response_truncated"] = True
                previous = encode(payload) if isinstance(payload, (dict, list)) else payload
                if not truncated and isinstance(previous, str) and len(previous) > 4096:
                    payload = previous[:4096]
                    repair_inputs["previous_response_truncated"] = True
                self.observer.emit(
                    "memory.model_repair",
                    data={"model_role": role, "validation_error": feedback, "next_attempt": 2,
                          "original_events": len(inputs.get("events", [])),
                          "repair_events": len(repair_inputs.get("events", []))},
                )
                request = replace(
                    request,
                    task_instruction=instruction + repair_instruction,
                    input_data={
                        **repair_inputs,
                        **({} if truncated else {"previous_response": payload}),
                        "validation_error": feedback,
                    },
                )

    @staticmethod
    def extraction_inputs(events):
        # Old memory in a goal is never submitted to the extractor as new evidence.
        inputs = []
        for old in events:
            data = old.model_dump(mode="json")
            if old.event_type == "goal_created":
                data["payload"] = {k: v for k, v in old.payload.items() if k != "context"}
            data["payload"] = bounded_data(data["payload"])
            inputs.append(data)
        return inputs

    def _visible_source_value(self, event, pointer):
        raw = event.model_dump(mode="json")
        try:
            value = pointer_value(raw, pointer)
            views = (self.extraction_inputs([event])[0], bounded_data(raw))
            if all(encode(pointer_value(view, pointer)) == encode(value) for view in views):
                return value
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        raise ValueError("SOURCE_VALUE_NOT_FULLY_VISIBLE")

    def _metadata_quote(self, event, pointer):
        source = (event.event_type, pointer)
        if source == ("task_result", "/payload/execution_status"):
            value = self._visible_source_value(event, pointer)
            return value if value in ("COMPLETED", "FAILED", "CANCELLED") else None
        if event.event_type == "goal_created" and pointer in {
            "/payload/inputs/a_share_trade_date",
            "/payload/inputs/us_market_session_date",
            "/payload/inputs/local_datetime",
        }:
            value = self._visible_source_value(event, pointer)
            if not isinstance(value, str) or len(value) > 32:
                return None
            try:
                parsed = (
                    datetime.fromisoformat(value) if pointer.endswith("/local_datetime")
                    else date.fromisoformat(value)
                )
            except ValueError:
                return None
            if parsed.isoformat() == value and (
                not isinstance(parsed, datetime) or parsed.tzinfo is not None
            ):
                return value
        return None

    async def check_extraction(self, extraction, event, allowed):
        event_id = event.event_id
        ids = [fact.candidate_id for fact in extraction.facts]
        if len(ids) != len(set(ids)):
            raise ValueError("DUPLICATE_CANDIDATE_ID")
        eligible = []
        summaries = []
        for candidate in (*extraction.facts, *extraction.summaries):
            # Old facts and summaries cannot be new evidence; discard them before
            # validating quotes that will never be used for this event.
            if not any(e.event_id == event_id for e in candidate.evidence):
                continue
            sources = []
            for evidence in candidate.evidence:
                try:
                    restored_metadata = False
                    try:
                        source = await self.io(self.storage.source, evidence, allowed)
                    except ValueError as error:
                        if str(error) != "SOURCE_TEXT_REQUIRES_QUOTE" or isinstance(candidate, FactCandidate):
                            raise
                        quote = self._metadata_quote(allowed[evidence.event_id], evidence.pointer)
                        if quote is None:
                            raise
                        source = await self.io(
                            self.storage.source, evidence.model_copy(update={"quote": quote}), allowed,
                        )
                        restored_metadata = True
                    if source.quote is None:
                        self._visible_source_value(allowed[source.event_id], source.pointer)
                    sources.append(source)
                    if source.quote != evidence.quote:
                        self.observer.emit("memory.source_quote_restored", data={
                            "source_event_id": evidence.event_id, "pointer": source.pointer,
                            "method": (
                                "exact_metadata_value" if restored_metadata
                                else "unique_markdown_bold_span"
                            ),
                        })
                except ValueError as error:
                    raise MemoryValidationError(
                        str(error), invalid_evidence=evidence.model_dump(mode="json")
                    ) from error
            candidate = candidate.model_copy(update={
                "evidence": [e.model_copy(update={"quote": s.quote})
                             for e, s in zip(candidate.evidence, sources, strict=True)],
            })
            if isinstance(candidate, FactCandidate) and direct_fact_evidence(event, sources):
                eligible.append(candidate)
            elif not isinstance(candidate, FactCandidate):
                summaries.append(candidate)
        todos = [
            change for change in getattr(extraction, "todos", ())
            if quote_offset(event, change) is not None
        ]
        if todos:
            summaries = [
                summary.model_copy(update={
                    "text": preserve_relative_summary_dates(
                        summary.text, event.payload["content"], todos,
                    ),
                })
                for summary in summaries
            ]
            return TodoExtraction(facts=eligible, summaries=summaries, todos=todos)
        return Extraction(facts=eligible, summaries=summaries)

    async def todo_inputs(self, inputs, events):
        dates = {
            event.event_id: event.occurred_at.astimezone(ZoneInfo(event.timezone)).date().isoformat()
            for event in events if captures_todos(event)
        }
        if not dates:
            return False
        inputs["todo_local_dates"] = dates
        inputs["open_todo_titles"] = await self.io(TodoStore(self.storage).titles)
        return True

    async def extract_batch(self, event):
        event_ids = await self.io(self.storage.batch_events, event, EXTRACTION_WINDOW)
        if len(event_ids) < 2:
            return
        rows = await self.io(
            self.storage.event_rows,
            request_id=event.request_id,
            conversation_id=event.conversation_id,
            through_event_id=event_ids[0],
            limit=EXTRACTION_WINDOW + 1 - len(event_ids),
        )
        events = {}
        history_ids = [row["event_id"] for row in reversed(rows) if row["event_id"] != event.event_id]
        for event_id in history_ids + event_ids:
            events[event_id] = await self.io(self.storage.load_event, event_id)
        prefixes = {}
        prefix = {}
        for event_id, item in events.items():
            prefix[event_id] = item
            if event_id in event_ids:
                prefixes[event_id] = prefix.copy()

        async def validate(batch):
            if sorted(entry.event_id for entry in batch.events) != sorted(event_ids):
                raise ValueError("INVALID_EXTRACTION_BATCH_EVENTS")
            return {
                entry.event_id: await self.check_extraction(
                    entry, events[entry.event_id], prefixes[entry.event_id]
                )
                for entry in batch.events
            }

        inputs = {"new_event_ids": event_ids, "events": self.extraction_inputs(events.values())}
        capture = await self.todo_inputs(inputs, (events[event_id] for event_id in event_ids))
        try:
            extractions, name = await self.call(
                "memory_extract", prompt_text.EXTRACT_BATCH + (prompt_text.EXTRACT_TODOS if capture else ""),
                inputs, TodoBatchExtraction if capture else BatchExtraction, validate=validate,
            )
        except ModelCallError as error:
            if error.code not in {"MODEL_RESPONSE_INVALID", "MODEL_RESPONSE_TRUNCATED"}:
                raise
            await self.io(self.storage.unbatch_events, event_ids)
            self.observer.emit("memory.extract_batch_fallback", data={
                "reason": error.code, "event_count": len(event_ids),
            })
            return
        await self.io(self.storage.save_batch, extractions, encode({"extractor": name}))

    async def extract(self, state):
        event_id = state["event_id"]
        event = await self.io(self.storage.load_event, event_id)
        rows = await self.io(
            self.storage.event_rows,
            request_id=event.request_id,
            conversation_id=event.conversation_id,
            through_event_id=event_id,
            limit=EXTRACTION_WINDOW,
        )
        allowed = {}
        for row in rows:
            old = await self.io(self.storage.load_event, row["event_id"])
            allowed[old.event_id] = old
        inputs = {"new_event_id": event_id, "events": self.extraction_inputs(allowed.values())}
        capture = captures_todos(event)
        schema = TodoExtraction if capture else Extraction
        job = await self.io(self.storage.job, event_id)
        import json

        info = json.loads(job["model_info"] or "{}")

        async def checked_extraction(extraction):
            return await self.check_extraction(extraction, event, allowed)

        extraction = None
        if job["extraction"]:
            try:
                extraction = await checked_extraction(
                    schema.model_validate_json(job["extraction"])
                )
            except ValueError:
                # Older/invalid cached output is not evidence and must be regenerated.
                await self.io(self.storage.update_job, event_id, extraction=None, verification=None)
        if extraction is None:
            await self.todo_inputs(inputs, [event])
            extraction, name = await self.call(
                "memory_extract",
                EXTRACT + (prompt_text.EXTRACT_TODOS if capture else ""),
                inputs,
                schema,
                validate=checked_extraction,
            )
            info["extractor"] = name
        # Only validated output is cached. Retry cannot be poisoned by an invalid source/status.
        await self.io(
            self.storage.update_job,
            event_id,
            extraction=extraction.model_dump_json(),
            model_info=encode(info),
            derived="extracting",
        )
        return {"extraction": extraction, "allowed_events": allowed, "model_info": info}

    async def verify(self, state):
        revision, all_memories, vectors = await self.io(self.storage.snapshot)
        event = state["allowed_events"][state["event_id"]]
        facts = state["extraction"].facts
        exact = [
            m
            for m in all_memories.values()
            if m.layer == "m1"
            and any(
                m.subject == f.subject and m.scope == f.scope and m.fact_key == f.fact_key
                for f in facts
            )
        ]
        query = " ".join(f.text for f in facts)
        keywords = await self.io(self.storage.keyword_ranks, query)
        preference_history = {}
        expanded = [
            all_memories[mid]
            for mid in keywords.get("m1", [])
            if mid in all_memories
            and any(
                all_memories[mid].subject == f.subject and all_memories[mid].scope == f.scope
                for f in facts
            )
        ]
        existing = {m.memory_id: m for m in (*exact, *expanded[:30])}
        info = dict(state["model_info"])
        if facts and vectors:
            try:
                embeddings, tag = await self.embed([query], background=True)
                similar = await self.io(
                    similar_facts, all_memories, vectors, embeddings[0], tag, facts
                )
                existing.update({m.memory_id: m for m in similar})
            except Exception:
                info["matching"] = "bm25_and_exact_keys"
        if event.event_type == "user_message" and any(f.inferred_preference for f in facts):
            summary_text = " ".join(summary.text for summary in state["extraction"].summaries)
            ranked = await self.io(self.storage.keyword_ranks, f"{query} {summary_text}")
            for mid in ranked.get("m2", []):
                memory = all_memories.get(mid)
                if memory is None or memory.request_id == event.request_id:
                    continue
                source = memory.anchor_source()
                if not source or source.source_role != "user" or source.event_id in preference_history:
                    continue
                try:
                    old = await self.io(self.storage.load_event, source.event_id, max_bytes=16000)
                except PersistenceError:
                    continue
                if (
                    old.event_type == "user_message"
                    and old.project_id == event.project_id
                    and old.occurred_at < event.occurred_at
                ):
                    preference_history[old.event_id] = old
                    if len(preference_history) == PREFERENCE_HISTORY_LIMIT:
                        break
        facts = [f for f in facts if not f.inferred_preference or preference_history]

        async def checked_verification(verification):
            if sorted(d.candidate_id for d in verification.decisions) != sorted(
                f.candidate_id for f in facts
            ):
                raise ValueError("INCOMPLETE_VERIFICATION")
            self.build_changes(
                {
                    **state, "verification": verification, "existing": existing, "model_info": info,
                    "preference_history": preference_history,
                }
            )
            return verification

        if facts:
            cited_event_ids = {source.event_id for fact in facts for source in fact.evidence}
            inputs = {
                "candidates": [fact.model_dump(mode="json") for fact in facts],
                "events": [
                    bounded_data(event.model_dump(mode="json"))
                    for event in state["allowed_events"].values()
                    if event.event_id in cited_event_ids
                ],
                "existing": [memory.context() for memory in existing.values()],
            }
            if preference_history:
                inputs["preference_history"] = self.extraction_inputs(preference_history.values())
            verification, name = await self.call(
                "memory_verify", VERIFY + (prompt_text.VERIFY_INFERRED_PREFERENCE if preference_history else ""),
                inputs, Verification, validate=checked_verification
            )
            info["verifier"] = name
        else:
            verification = Verification(decisions=[])
        await self.io(
            self.storage.update_job,
            state["event_id"],
            verification=verification.model_dump_json(),
            model_info=encode(info),
        )
        return {
            "verification": verification,
            "existing": existing,
            "revision": revision,
            "model_info": info,
            "preference_history": preference_history,
        }

    async def commit(self, state):
        changed = await self.io(self.build_changes, state)
        await self.io(
            self.storage.commit_memories, state["event_id"], changed, state["revision"],
            todo_event=state["allowed_events"][state["event_id"]],
            todo_changes=getattr(state["extraction"], "todos", ()),
        )
        return {"committed_memory_ids": [m.memory_id for m in changed]}

    def build_changes(self, state):
        event = state["allowed_events"][state["event_id"]]
        facts = {c.candidate_id: c for c in state["extraction"].facts}
        existing = state["existing"]
        changes, accepted = {}, []
        now = utcnow()
        for decision in state["verification"].decisions:
            candidate = facts[decision.candidate_id]
            if decision.verification != "supported" or decision.operation == "ignore":
                continue
            if candidate.scope.kind == "project" and candidate.scope.project_id != event.project_id:
                raise ValueError("UNVERIFIED_PROJECT_SCOPE")
            sources = [self.storage.source(e, state["allowed_events"]) for e in candidate.evidence]
            # Assistant echoes and goals cannot create durable personal assertions.
            if not direct_fact_evidence(event, sources):
                continue
            if candidate.inferred_preference:
                history = state.get("preference_history", {})
                if (
                    event.event_type != "user_message"
                    or candidate.subject != "user"
                    or (event.project_id and candidate.scope.kind != "project")
                    or not decision.supporting_choices
                ):
                    raise ValueError("INSUFFICIENT_PREFERENCE_EVIDENCE")
                for evidence in decision.supporting_choices:
                    old = history.get(evidence.event_id)
                    if (
                        old is None or old.request_id == event.request_id
                        or evidence.pointer != "/payload/content"
                        or not evidence.quote
                        or evidence.quote not in str(bounded_data(old.payload).get("content", ""))
                    ):
                        raise ValueError("INVALID_PREFERENCE_EVIDENCE")
                    source = self.storage.source(evidence, history)
                    if source not in sources:
                        sources.append(source)
                if not any(
                    s.event_id == event.event_id and s.pointer == "/payload/content" and s.quote
                    for s in sources
                ):
                    raise ValueError("INSUFFICIENT_PREFERENCE_EVIDENCE")
            if len(decision.matched_ids) != len(set(decision.matched_ids)):
                raise ValueError("DUPLICATE_MATCHED_ID")
            matched = []
            for mid in decision.matched_ids:
                old = changes.get(mid, existing.get(mid))
                if old is None or old.subject != candidate.subject or old.scope != candidate.scope:
                    raise ValueError("INVALID_FACT_MATCH")
                matched.append(old)
            # A new conflict joins every member; otherwise one overwritten group
            # ID could disconnect earlier contradictory evidence.
            groups = {old.conflict_group_id for old in matched if old.conflict_group_id}
            if groups:
                for old in existing.values():
                    if old.conflict_group_id in groups and old.memory_id not in {
                        m.memory_id for m in matched
                    }:
                        matched.append(old)
            matched_ids = [old.memory_id for old in matched]
            if candidate.inferred_preference and any(
                old.assertion_type == "explicit" for old in matched
            ):
                raise ValueError("INFERRED_PREFERENCE_CANNOT_CHANGE_EXPLICIT_FACT")
            if decision.operation != "new" and not matched:
                raise ValueError("MISSING_FACT_MATCH")
            if decision.operation == "new" and matched:
                raise ValueError("NEW_FACT_CANNOT_REUSE_MATCHED_SLOT")
            if decision.operation == "new":
                matching_facts = [
                    old for old in existing.values()
                    if old.fact_key == candidate.fact_key
                    and old.subject == candidate.subject
                    and old.scope == candidate.scope
                ]
                if matching_facts:
                    raise MemoryValidationError(
                        "EXISTING_FACT_NOT_MATCHED",
                        candidate_id=candidate.candidate_id,
                        matching_facts=[
                            {
                                "memory_id": old.memory_id,
                                "fact_key": old.fact_key,
                                "state": old.state,
                                "value": old.value,
                            }
                            for old in matching_facts
                        ],
                    )
            if decision.operation == "coexist" and any(
                old.fact_key != matched[0].fact_key
                or old.state != "active"
                or digest(old.value) == digest(candidate.value)
                for old in matched
            ):
                raise MemoryValidationError(
                    "INVALID_COEXISTING_FACT",
                    candidate_id=candidate.candidate_id,
                    matched_facts=[
                        {
                            "memory_id": old.memory_id,
                            "fact_key": old.fact_key,
                            "state": old.state,
                            "value": old.value,
                            "same_value": digest(old.value) == digest(candidate.value),
                        }
                        for old in matched
                    ],
                )
            if decision.operation in {"replace", "correct"} and any(
                max(s.occurred_at for s in old.sources) > event.occurred_at for old in matched
            ):
                # Delayed work must be reconsidered as historical evidence, not overwrite.
                raise ValueError("STALE_FACT_CHANGE")
            if decision.operation == "reinforce":
                for old in matched:
                    value = (
                        decision.canonical_value
                        if decision.canonical_value is not None
                        else candidate.value
                    )
                    if digest(old.value) != digest(value):
                        raise ValueError("REINFORCE_DIFFERENT_VALUE")
                    refs = {(s.event_id, s.pointer, s.quote): s for s in (*old.sources, *sources)}
                    update = {"sources": list(refs.values())}
                    if (
                        old.assertion_type == "inferred"
                        and event.event_type == "user_message"
                        and not candidate.inferred_preference
                    ):
                        update["assertion_type"] = "explicit"
                    for field in ("valid_from", "valid_to"):
                        value = getattr(candidate, field)
                        if getattr(old, field) is None and value and value.origin == "explicit":
                            update[field] = value
                    changes[old.memory_id] = old.model_copy(update=update)
                    accepted.append(old.memory_id)
                continue
            mid = stable_id(event.event_id, "m1", candidate.candidate_id)
            group = (
                stable_id(event.event_id, "conflict", candidate.candidate_id)
                if decision.operation == "conflict"
                else None
            )
            memory = StoredMemory(
                memory_id=mid,
                layer="m1",
                text=candidate.text,
                subject=candidate.subject,
                fact_key=matched[0].fact_key if matched else candidate.fact_key,
                value=candidate.value,
                scope=candidate.scope,
                sources=sources,
                state="conflicted" if group else "active",
                verification_reason=decision.reason,
                assertion_type=(
                    "inferred" if candidate.inferred_preference
                    else "observed" if event.event_type == "task_result"
                    else "explicit"
                ),
                recorded_at=(
                    event.occurred_at if candidate.inferred_preference
                    else min(s.occurred_at for s in sources)
                ),
                created_at=now,
                updated_at=now,
                valid_from=candidate.valid_from,
                valid_to=candidate.valid_to,
                supersedes=matched_ids if decision.operation == "replace" else [],
                corrects=matched_ids if decision.operation == "correct" else [],
                conflict_group_id=group,
                request_id=event.request_id,
                extractor_model=state["model_info"].get("extractor"),
                verifier_model=state["model_info"].get("verifier"),
                prompt_version=PROMPT_VERSION,
            )
            changes[mid] = memory
            for old in matched:
                update = {}
                if decision.operation == "replace":
                    update = {"state": "superseded", "valid_to": candidate.valid_from}
                elif decision.operation == "correct":
                    update = {"state": "corrected"}
                elif group:
                    update = {"state": "conflicted", "conflict_group_id": group}
                if update:
                    changes[old.memory_id] = old.model_copy(update=update)
            accepted.extend([mid, *matched_ids])
        for index, summary in enumerate(state["extraction"].summaries):
            sources = [self.storage.source(e, state["allowed_events"]) for e in summary.evidence]
            if not any(s.event_id == event.event_id for s in sources):
                continue
            mid = stable_id(event.event_id, "m2", str(index))
            changes[mid] = StoredMemory(
                memory_id=mid,
                layer="m2",
                text=summary.text,
                sources=sources,
                scope=Scope(kind="project", project_id=event.project_id)
                if event.project_id
                else Scope(),
                recorded_at=event.occurred_at,
                created_at=now,
                updated_at=now,
                request_id=event.request_id,
                event_kind=summary.event_kind,
                actions=summary.actions,
                facts=summary.facts,
                assertion_type=(
                    "explicit"
                    if event.event_type == "user_message"
                    else "observed"
                    if event.event_type == "task_result"
                    else "inferred"
                ),
                outcome=(
                    {
                        k: event.payload[k]
                        for k in ("run_id", "execution_status", "output_complete", "diagnostics")
                        if k in event.payload
                    }
                    if event.event_type == "task_result"
                    else summary.outcome
                ),
                artifact_refs=(
                    event.payload.get("artifacts", [])
                    if event.event_type == "task_result"
                    else summary.artifact_refs
                ),
                related_memory_ids=list(dict.fromkeys(accepted)),
                extractor_model=state["model_info"].get("extractor"),
                prompt_version=PROMPT_VERSION,
            )
        for decision in state["verification"].decisions:
            if decision.verification != "uncertain":
                continue
            candidate = facts[decision.candidate_id]
            sources = [self.storage.source(e, state["allowed_events"]) for e in candidate.evidence]
            if not any(source.event_id == event.event_id for source in sources):
                continue
            mid = stable_id(event.event_id, "m2-uncertain", candidate.candidate_id)
            changes[mid] = StoredMemory(
                memory_id=mid,
                layer="m2",
                text=prompt_text.UNVERIFIED_CANDIDATE_PREFIX + candidate.text,
                sources=sources,
                verification_state="uncertain",
                verification_reason=decision.reason,
                scope=Scope(kind="project", project_id=event.project_id)
                if event.project_id
                else Scope(),
                assertion_type="inferred",
                recorded_at=event.occurred_at,
                created_at=now,
                updated_at=now,
                request_id=event.request_id,
                event_kind="unverified_candidate",
                extractor_model=state["model_info"].get("extractor"),
                verifier_model=state["model_info"].get("verifier"),
                prompt_version=PROMPT_VERSION,
            )
        return list(changes.values())


def similar_facts(memories, vectors, embedding, tag, facts):
    import numpy as np

    vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1 or not np.isfinite(vector).all() or not np.linalg.norm(vector):
        raise ValueError("INVALID_MATCH_EMBEDDING")
    vector = vector / np.linalg.norm(vector)
    scores = []
    for mid, memory in memories.items():
        row = vectors.get(mid)
        if memory.layer != "m1" or not any(
            memory.subject == f.subject and memory.scope == f.scope for f in facts
        ):
            continue
        if (
            row
            and row["model_tag"] == tag
            and row["dimension"] == vector.size
            and row["text_hash"] == digest(memory.text)
        ):
            value = np.frombuffer(row["vector"], dtype=np.float32)
            scores.append((float(value @ vector), mid))
    return [memories[mid] for _, mid in sorted(scores, reverse=True)[:30]]


def bounded_data(value, budget=12000):
    """Limit model input while keeping complete originals for source validation."""
    remaining = [budget]

    def visit(item):
        if isinstance(item, str):
            text = item[: max(0, remaining[0])]
            remaining[0] -= len(text)
            return text
        if isinstance(item, dict):
            return {k: visit(v) for k, v in item.items() if remaining[0] > 0 and k != "memory"}
        if isinstance(item, list):
            return [visit(v) for v in item[:40] if remaining[0] > 0]
        return item

    return visit(value)
