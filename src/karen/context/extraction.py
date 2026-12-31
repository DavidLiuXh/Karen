"""Extract, verify, then atomically apply source-backed memory changes."""

from __future__ import annotations

import asyncio
import os
import re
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
    FactDecision,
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
from .verification_wire import COMPACT_V1, PREFIX_V2, compact_existing, prefix_existing, verifier_wire_bytes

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


class BatchEvidenceRepair(MemoryValidationError):
    def __init__(self, failures):
        super().__init__("INVALID_BATCH_ENTRY_EVIDENCE", invalid_entries=failures)


class Extractor:
    def __init__(self, storage: Storage, model: ModelClient, background_ready, io, embed, observer):
        self.storage = storage
        self.model = model
        self.background_ready = background_ready
        self.io = io
        self.embed = embed
        self.observer = observer
        self.verification_wire = os.getenv("KAREN_MEMORY_VERIFY_WIRE", PREFIX_V2 if (getattr(model, "metadata", {}) or {}).get("memory_query_history_prefix_supported") is True else "")
        self._previous_verifier_rows = ()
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

    async def call(self, role, instruction, inputs, schema, *, validate=None, legacy_repair_wire=None, parse=None):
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
                scoped_repair = False
                try:
                    await self.background_ready()
                    response = await self.model.generate(
                        replace(
                            request,
                            timeout_seconds=max(0, deadline - asyncio.get_running_loop().time()),
                        )
                    )
                    payload = response.payload
                    if parse is not None:
                        result = await parse(payload, response.response_metadata.get("model"))
                    else:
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
                    elif isinstance(error, BatchEvidenceRepair):
                        scoped_repair = True
                        repair_instruction += prompt_text.BATCH_ENTRY_EVIDENCE_REPAIR
                    elif "invalid_evidence" in feedback:
                        repair_instruction += prompt_text.EXTRACTION_EVIDENCE_REPAIR
                    if attempt:
                        raise ModelCallError("MODEL_RESPONSE_INVALID",
                            "Memory evidence repair exhausted", details={"validation": feedback},
                        ) from error
                if legacy_repair_wire is not None:
                    instruction, inputs = legacy_repair_wire
                    self.observer.emit("memory.verify.compact_wire_fallback", data={"version": self.verification_wire})
                repair_inputs = dict(inputs)
                if scoped_repair:
                    failed = set(feedback["invalid_entries"])
                    repair_inputs["new_event_ids"] = [
                        event_id for event_id in inputs["new_event_ids"] if event_id in failed
                    ]
                    # Only events at or before the latest failed entry are
                    # admissible evidence for any repaired entry. Keep that
                    # prefix verbatim, including earlier valid entries as context.
                    end = max(i for i, e in enumerate(inputs["events"]) if e["event_id"] in failed)
                    repair_inputs["events"] = inputs["events"][:end + 1]
                    if "todo_local_dates" in inputs:
                        repair_inputs["todo_local_dates"] = {
                            k: v for k, v in inputs["todo_local_dates"].items() if k in failed
                        }
                    payload = {"events": [e for e in payload["events"] if e["event_id"] in failed]}
                elif role == "memory_extract" and len(inputs.get("events", [])) > 4:
                    new_ids = set(inputs.get("new_event_ids") or [inputs["new_event_id"]])
                    events = inputs["events"]
                    background = [e["event_id"] for e in events if e["event_id"] not in new_ids]
                    if "new_event_ids" in inputs:
                        keep = new_ids | set(background[-3:])
                        repair_inputs["events"] = [e for e in events if e["event_id"] in keep]
                    else:
                        recent = set(background[-3:])
                        repair_inputs["events"] = [
                            e for e in events if e["event_id"] in recent
                        ] + [e for e in events if e["event_id"] in new_ids]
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
                          "repair_events": len(repair_inputs.get("events", [])),
                          **({"repair_entries": len(repair_inputs["new_event_ids"])}
                             if scoped_repair else {})},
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
        if source == ("task_result", "/payload/phase"):
            value = self._visible_source_value(event, pointer)
            return value if value in ("reception", "planning", "validation", "saving", "compilation",
                                      "execution", "output", "finalization", "recording") else None
        if event.event_type == "task_result" and re.fullmatch(r"/payload/diagnostics/[0-9]+/(code|phase|severity|action)", pointer):
            value = self._visible_source_value(event, pointer)
            # A whole diagnostic identifier or enum is an exact machine value,
            # not a guessed quote or a user fact. Never repair free-form text.
            return value if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,127}", value) else None
        if event.event_type == "goal_created" and pointer in {
            "/payload/inputs/a_share_trade_date",
            "/payload/inputs/us_market_session_date",
            "/payload/inputs/local_datetime",
            "/payload/inputs/workflow_parameters/date",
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
                        if isinstance(candidate, FactCandidate):
                            raise
                        origin = allowed.get(evidence.event_id)
                        if origin is None:
                            raise
                        if str(error) == "INVALID_SOURCE_POINTER" and origin.event_type == "task_result" and (
                            evidence.pointer.startswith("/payload/") and not evidence.pointer.startswith("/payload/outputs/")
                            and isinstance(evidence.quote, str) and evidence.quote
                        ):
                            # Correct the omitted RunResult outputs wrapper only.
                            # Exact path and exact visible quote must both match;
                            # no arbitrary global quote search or invented evidence.
                            fixed = "/payload/outputs/" + evidence.pointer.removeprefix("/payload/")
                            try:
                                visible = pointer_value(self.extraction_inputs([origin])[0], fixed)
                            except (ValueError, TypeError, KeyError, IndexError):
                                raise error
                            if not isinstance(visible, str) or evidence.quote not in visible:
                                raise error
                            source = await self.io(self.storage.source,
                                evidence.model_copy(update={"pointer": fixed}), allowed)
                            self.observer.emit("memory.source_pointer_restored", data={
                                "source_event_id": evidence.event_id, "pointer": fixed,
                                "method": "exact_outputs_envelope"})
                        elif str(error) == "SOURCE_TEXT_REQUIRES_QUOTE":
                            quote = self._metadata_quote(origin, evidence.pointer)
                            if quote is None:
                                raise
                            source = await self.io(
                                self.storage.source, evidence.model_copy(update={"quote": quote}), allowed,
                            )
                            restored_metadata = True
                        else:
                            raise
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
                "evidence": [e.model_copy(update={"quote": s.quote, "pointer": s.pointer})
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

        checked = {}
        checked_models = {}
        repair_ids = None

        async def validate(batch, model_name, schema_failures=None):
            nonlocal repair_ids
            expected_ids = event_ids if repair_ids is None else repair_ids
            failures = dict(schema_failures or {})
            if sorted([entry.event_id for entry in batch.events] + list(failures)) != sorted(expected_ids):
                raise ValueError("INVALID_EXTRACTION_BATCH_EVENTS")
            valid = {}
            for entry in batch.events:
                event_id = entry.event_id
                try:
                    valid[event_id] = await self.check_extraction(
                        entry, events[event_id], prefixes[event_id],
                    )
                except MemoryValidationError as error:
                    failures[event_id] = error
            if failures:
                if repair_ids is not None:
                    # Each entry is already schema- and provenance-validated.
                    # Do not lose independently valid repairs if a sibling still fails.
                    checked.update(valid)
                    checked_models.update(dict.fromkeys(valid, model_name))
                    raise next(iter(failures.values()))
                if not valid or any(captures_todos(events[key]) for key in failures):
                    # Without clean rows there is nothing to save. Todo updates
                    # can also depend on titles inferred from earlier batch rows.
                    raise next(iter(failures.values()))
                checked.update(valid)
                checked_models.update(dict.fromkeys(valid, model_name))
                repair_ids = [event_id for event_id in event_ids if event_id in failures]
                raise BatchEvidenceRepair({key: error.feedback for key, error in failures.items()})
            checked_models.update(dict.fromkeys(valid, model_name))
            return {**checked, **valid}

        inputs = {"new_event_ids": event_ids, "events": self.extraction_inputs(events.values())}
        capture = await self.todo_inputs(inputs, (events[event_id] for event_id in event_ids))
        schema = TodoBatchExtraction if capture else BatchExtraction

        async def parse(payload, model_name):
            try:
                batch = schema.model_validate(payload)
            except ValidationError as error:
                # Scope only errors confined to independent extraction fields
                # inside a complete, unambiguous batch envelope.
                if not isinstance(payload, dict) or set(payload) != {"events"}:
                    raise
                rows = payload["events"]
                if not isinstance(rows, list) or not all(
                    isinstance(row, dict) and type(row.get("event_id")) is str for row in rows
                ):
                    raise
                row_ids = [row["event_id"] for row in rows]
                expected_ids = event_ids if repair_ids is None else repair_ids
                if len(row_ids) != len(expected_ids) or set(row_ids) != set(expected_ids):
                    raise
                schema_errors = {}
                for item in error.errors(include_input=False, include_url=False):
                    loc = item["loc"]
                    if (
                        len(loc) < 3 or loc[0] != "events" or type(loc[1]) is not int
                        or not 0 <= loc[1] < len(rows) or loc[2] not in {"facts", "summaries"}
                    ):
                        raise
                    schema_errors.setdefault(row_ids[loc[1]], []).append({
                        "path": list(loc[2:]), "type": item["type"],
                    })
                if not schema_errors:
                    raise
                broken = {
                    key: MemoryValidationError("INVALID_BATCH_ENTRY_SCHEMA", validation=items)
                    for key, items in schema_errors.items()
                }
                if len(broken) == len(rows) or any(captures_todos(events[key]) for key in broken):
                    raise
                batch = schema.model_validate({
                    "events": [row for row in rows if row["event_id"] not in broken],
                })
                return await validate(batch, model_name, broken)
            return await validate(batch, model_name)

        try:
            extractions, _ = await self.call(
                "memory_extract", prompt_text.EXTRACT_BATCH + (prompt_text.EXTRACT_TODOS if capture else ""),
                inputs, schema, parse=parse,
            )
        except ModelCallError as error:
            if error.code not in {"MODEL_RESPONSE_INVALID", "MODEL_RESPONSE_TRUNCATED"}:
                raise
            # TODO mutations can depend on earlier entries. Keep their original
            # fallback and sequence semantics rather than committing a subset.
            unresolved = [event_id for event_id in event_ids if event_id not in checked]
            # A failed tool/assistant/goal row cannot change the todo state.
            # Keep validated rows, including todo rows, if EVERY unresolved
            # row is incapable of todo mutations; sequence is still enforced
            # by next_job. Never retain a subset across an unresolved todo row.
            preserved = {} if any(captures_todos(events[key]) for key in unresolved) else checked
            unresolved = [event_id for event_id in event_ids if event_id not in preserved]
            await self.io(
                self.storage.finish_batch_extraction, preserved, checked_models, unresolved,
            )
            self.observer.emit("memory.extract_batch_fallback", data={
                "reason": error.code, "event_count": len(unresolved),
                "preserved_entries": len(preserved),
            })
            return
        await self.io(self.storage.finish_batch_extraction, extractions, checked_models)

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

    @staticmethod
    def committed_evidence_replay(event, facts, memories):
        """Reuse a supported assertion only for its identical immutable M3 event."""
        if len(facts) != 1 or event.event_type != "user_message" or event.redacted_fields:
            return None
        fact, = facts
        if (
            fact.subject != "user" or fact.inferred_preference
            or fact.valid_from is not None or fact.valid_to is not None
            or (event.project_id is not None) != (fact.scope.kind == "project")
            or fact.scope.project_id != event.project_id
            or len(fact.evidence) != 1
            or event.payload != {"content": fact.text}
        ):
            return None
        evidence, = fact.evidence
        if (
            evidence.event_id != event.event_id or evidence.pointer != "/payload/content"
            or evidence.quote != fact.text
        ):
            return None
        # Another record in this subject/scope may be an alias, version, or
        # conflicting assertion. The normal verifier must see all such cases.
        scope_records = [
            old for old in memories.values()
            if old.layer == "m1" and old.subject == fact.subject and old.scope == fact.scope
        ]
        if len(scope_records) != 1:
            return None
        old, = scope_records
        if (
            old.state != "active" or old.verification_state != "supported"
            or old.assertion_type != "explicit" or old.revision <= 0
            or not old.verification_reason or old.prompt_version != PROMPT_VERSION
            or old.memory_id != stable_id(event.event_id, "m1", fact.candidate_id)
            or old.fact_key != fact.fact_key or old.text != fact.text
            or digest(old.value) != digest(fact.value)
            or old.valid_from is not None or old.valid_to is not None
            or old.conflict_group_id or old.supersedes or old.corrects
            or old.request_id != event.request_id or old.recorded_at != event.occurred_at
            or len(old.sources) != 1
        ):
            return None
        source, = old.sources
        if (
            source.source_role != "user" or source.storage_state != "persisted"
            or source.event_id != evidence.event_id or source.pointer != evidence.pointer
            or source.quote != evidence.quote or source.occurred_at != event.occurred_at
        ):
            return None
        return old

    async def verify(self, state):
        revision, all_memories, vectors = await self.io(self.storage.snapshot)
        event = state["allowed_events"][state["event_id"]]
        facts = state["extraction"].facts
        reused = self.committed_evidence_replay(event, facts, all_memories)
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
        keywords = {} if reused is not None else await self.io(self.storage.keyword_ranks, query)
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
        if reused is None and facts and vectors:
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

        if reused is not None:
            info["verifier_reuse"] = "same_committed_event"
            verification = await checked_verification(Verification(decisions=[FactDecision(
                candidate_id=facts[0].candidate_id, verification="supported", operation="reinforce",
                matched_ids=[reused.memory_id], reason=prompt_text.VERIFY_SAME_EVENT_REUSE_REASON,
            )]))
            self.observer.emit("memory.verify.reuse", data={"mode": "same_committed_event"})
        elif facts:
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
            instruction = VERIFY + (prompt_text.VERIFY_INFERRED_PREFERENCE if preference_history else "")
            legacy_repair_wire = None
            if (self.verification_wire == PREFIX_V2 and inputs["existing"]
                    and verifier_wire_bytes(instruction, inputs) >= 8192):
                packed = prefix_existing(inputs, self._previous_verifier_rows)
                if packed is not None:
                    encoded, ordered = packed
                    packed_instruction = instruction + prompt_text.VERIFY_PREFIX_EXISTING_V2
                    before = verifier_wire_bytes(instruction, inputs)
                    after = verifier_wire_bytes(packed_instruction, encoded)
                    if after + 512 < before:
                        self.observer.emit("memory.verify.compact_wire", data={
                            "version": PREFIX_V2, "original_bytes": before, "compact_bytes": after,
                            "existing_row_count": len(ordered),
                            "shared_row_count": sum(row in self._previous_verifier_rows for row in ordered),
                        })
                        self._previous_verifier_rows = tuple(ordered)
                        legacy_repair_wire = instruction, inputs
                        inputs, instruction = encoded, packed_instruction
            elif self.verification_wire == COMPACT_V1 and inputs["existing"]:
                encoded = {
                    **compact_existing(inputs["existing"]),
                    **{key: value for key, value in inputs.items() if key != "existing"},
                }
                compact_instruction = instruction + prompt_text.VERIFY_COMPACT_EXISTING_V1
                before = verifier_wire_bytes(instruction, inputs)
                after = verifier_wire_bytes(compact_instruction, encoded)
                if after < before:
                    self.observer.emit("memory.verify.compact_wire", data={
                        "version": COMPACT_V1, "original_bytes": before, "compact_bytes": after,
                        "existing_row_count": len(inputs["existing"]),
                    })
                    legacy_repair_wire = (instruction, inputs)
                    inputs, instruction = encoded, compact_instruction
            verification, name = await self.call(
                "memory_verify", instruction, inputs, Verification,
                validate=checked_verification, legacy_repair_wire=legacy_repair_wire,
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
