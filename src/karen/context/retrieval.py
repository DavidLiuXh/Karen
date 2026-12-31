"""Current-input analysis, hybrid retrieval, relation bundles and bounded recall."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from typing import TypedDict
from unicodedata import normalize

import numpy as np
from dynamic_graph.models.client import ModelCallError, ModelRequest, expanded_output_budget
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from ..message import messages
from . import prompts as prompt_text
from .contracts import (
    DetailQuery,
    History,
    MemoryHit,
    PersistenceError,
    QueryAnalysis,
    Ranking,
    RecallQuery,
    RecallResult,
    TimeRange,
)
from .prompts import MEMORY_SYSTEM, QUERY, RERANK, TRUNCATION_REPAIR
from .recall_scope import recall_scope
from .storage import digest, encode, terms

DISCUSSION_MAX_SCOPES = 24
DISCUSSION_MAX_EXCHANGES = 12
DISCUSSION_READ_BYTES = 64 * 1024

RECALL_TIMEOUT_SECONDS = 600
RERANK_TIMEOUT_SECONDS = 480
RERANK_MAX_OUTPUT_TOKENS = 32768


_HISTORY_GAP = "\n[…]\n"


def history_excerpt(text, limit, *, query="", quotes=()):
    """Retain bounded original spans, prioritizing cited and topical locations.

    This projection is not a replacement for verbatim history. Missing spans
    are marked, and callers must retain their incomplete/truncated status.
    """
    if len(text) <= limit:
        return text
    if limit <= len(_HISTORY_GAP):
        return ""
    if limit <= 2 * len(_HISTORY_GAP):
        return _HISTORY_GAP + text[-(limit - len(_HISTORY_GAP)):]
    query_quotes = [next(x for x in match if x) for match in re.findall(
        r'"([^"\n]+)"|“([^”\n]+)”|「([^」\n]+)」', query)]
    explicit = [q for q in dict.fromkeys(query_quotes)
                if len(q) <= limit - 2 * len(_HISTORY_GAP)][:8]
    exact = [q for q in dict.fromkeys(quotes)
             if isinstance(q, str) and q.strip() and len(q) <= limit - 2 * len(_HISTORY_GAP)
             and q not in explicit][:16]
    cues = sorted({w for w in terms(query) if len(w) >= 2 and w not in FALLBACK_STOP_WORDS},
                  key=lambda w: (-len(w), w))[:24] if query else []
    explicit_patterns = [re.compile(re.escape(q)) for q in explicit]
    exact_patterns = [re.compile(re.escape(q)) for q in exact]
    cue_patterns = [re.compile(
        r"(?<![a-z0-9_])" + re.escape(w) + r"(?![a-z0-9_])" if w.isascii() else re.escape(w),
        re.I,
    ) for w in cues]

    # Reserve space for both endpoints even when the query mentions no exact
    # term from the answer (for example, a pronoun referring to its result).
    capacity = limit - 2 * len(_HISTORY_GAP)
    edge = capacity // 5
    largest_quote = max((len(q) for q in (*explicit, *exact) if q in text), default=0)
    edge = min(edge, max(0, (capacity - largest_quote) // 2))
    middle_size = capacity - 2 * edge
    candidates = set()
    for pattern in (*explicit_patterns, *exact_patterns, *cue_patterns):
        # Bound work even for repetitive sources: only a handful of leading
        # occurrences and the final occurrence can propose a centered span.
        first = []
        last = None
        for hit in pattern.finditer(text):
            if len(first) < 4:
                first.append(hit)
            last = hit
        if last is None:
            continue
        for hit in (*first, last):
            offset = hit.start() - max(0, (middle_size - len(hit[0])) // 2)
            start = max(0, min(offset, len(text) - middle_size))
            candidates.add(start)
    if not candidates:
        available = limit - len(_HISTORY_GAP)
        head = available // 2
        return text[:head] + _HISTORY_GAP + text[-(available - head):]

    def score(start):
        sample = text[start:start + middle_size]
        return (sum(p.search(sample) is not None for p in explicit_patterns),
                sum(p.search(sample) is not None for p in exact_patterns),
                sum(len(w) for w, p in zip(cues, cue_patterns) if p.search(sample)), start)

    middle = max(candidates, key=score)
    spans = sorted([(0, edge), (middle, middle + middle_size), (len(text) - edge, len(text))])
    merged = []
    for start, end in spans:
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    # If a long exact quote consumes the center budget, keep a gap marker
    # around the omitted endpoints, even when no endpoint text fits.
    segments = []
    previous = 0
    for start, end in merged:
        if start > previous:
            segments.append(_HISTORY_GAP)
        segments.append(text[start:end])
        previous = end
    if previous < len(text):
        segments.append(_HISTORY_GAP)
    return "".join(segments)


def history_excerpt_bytes(text, budget, *, query="", quotes=()):
    if len(text.encode()) <= budget:
        return text
    limit = min(len(text), budget)
    while limit:
        excerpt = history_excerpt(text, limit, query=query, quotes=quotes)
        actual = len(excerpt.encode())
        if actual <= budget:
            return excerpt
        limit = min(limit - 1, limit * budget // actual)
    return ""


def _history_quotes(memories, selected_ids):
    result = {}
    for memory in memories:
        if memory is None or memory.verification_state != "supported":
            continue
        for source in memory.sources:
            if source.event_id in selected_ids and source.quote:
                result.setdefault(source.event_id, []).append(source.quote)
    return result


def history_payload_preview(payload, *, query, quotes=(), limit=600):
    """Keep reranking's locating clues on the same bounded original-span path."""
    # The wire field is a preview string of the JSON payload, not a parser
    # input; preserve literal JSON escaping when highlighting a source quote.
    return history_excerpt_bytes(
        encode(payload), limit, query=query, quotes=[encode(q)[1:-1] for q in quotes],
    )


def _history_visible(event, query, analysis):
    # Summaries may carry globally reusable facts, but a raw dialogue
    # preview must remain in the current project and requested time range.
    return (event.project_id == query.project_id
            and event.request_id != query.request_id
            and event.event_id not in query.exclude_event_ids
            # The general raw-history route keeps the task's initial reference
            # clock across clarification. As in the pre-repair implementation,
            # apply the explicit requested time window / known-at constraint.
            and (analysis.time_range is None or
                 analysis.time_range.start <= event.occurred_at < analysis.time_range.end)
            and (analysis.time_mode != "known_at" or event.occurred_at <= analysis.at))


def fit_history_messages(messages, budget, *, query="", originals=None, cited_quotes=None):
    """Keep event identities while shortening original, relevant spans to fit."""
    messages = [dict(message) for message in messages]
    # The archive-recovery caller also packs unindexed role/content messages.
    # Keep an internal positional copy, without adding synthetic event IDs.
    original_bodies = [(originals or {}).get(m.get("event_id"), m["content"]) for m in messages]
    cited_quotes = cited_quotes or {}
    while len(encode(messages).encode()) > budget:
        index = max(range(len(messages)), key=lambda i: len(messages[i]["content"].encode()),
                    default=None)
        if index is None or not messages[index]["content"]:
            return []  # Even provenance alone cannot fit this boundary.
        longest = messages[index]
        quote = (longest.get("source") or {}).get("quote")
        quotes = (*cited_quotes.get(longest.get("event_id"), ()), quote)
        longest["content"] = history_excerpt(
            original_bodies[index], len(longest["content"]) // 2, query=query, quotes=quotes,
        )
        longest["truncated"] = True
    return messages


FALLBACK_STOP_WORDS = frozenset(
    {
        "我们",
        "你们",
        "他们",
        "这个",
        "那个",
        "什么",
        "需要",
        "可以",
        "请问",
        "一下",
        "帮我",
        "现在",
        "今天",
        "昨天",
        "之前",
        "如何",
        "是不是",
        "the",
        "and",
        "with",
        "that",
        "this",
        "what",
        "please",
        "can",
        "you",
        "your",
    }
)


class RecallState(TypedDict, total=False):
    discussion_search: bool
    query: RecallQuery
    deadline: float
    analysis: QueryAnalysis
    degraded: list[str]
    revision: int
    memories: dict
    primary: list[str]
    bundles: dict
    scores: dict
    index_coverage: dict
    anchors: list
    ranking: Ranking
    result: RecallResult


def _discussion_normal(value):
    return normalize("NFKC", value).casefold()


def _discussion_term(value):
    key = _discussion_normal(value.strip())
    if not 2 <= len(key) <= 80:
        return None
    if key.isascii():
        if len(key) < 3 or not any(c.isalpha() for c in key):
            return None
        return re.compile(r"(?<![a-z0-9_])" + re.escape(key) + r"(?![a-z0-9_])")
    return re.compile(re.escape(key))


async def discussion_exchanges(service, query, analysis, memories):
    """Recover distinct original exchanges, independently of semantic top-k.

    Only verified, topic-matched memory records already in the owner's
    retrieval scope can nominate request IDs. Raw reads remain project/time
    scoped and capped; they do not search another project's journal.
    """
    raw_query = _discussion_normal(query.text)
    entities = [p for entity in analysis.entities[:8]
                if (p := _discussion_term(entity)) and p.search(raw_query)]
    if not entities:
        return [], False

    def matches(text):
        normalized = _discussion_normal(text or "")
        return any(p.search(normalized) for p in entities)

    excluded = set(query.exclude_event_ids)
    scopes, supporting, supporting_quotes = {}, {}, {}
    for memory in memories.values():
        if (memory.layer != "m2" or memory.verification_state != "supported"
                or memory.request_id == query.request_id
                or (memory.scope.kind != "global" and memory.scope.project_id != query.project_id)
                or not matches(memory.text)):
            continue
        anchors = [source for source in memory.sources if source.event_id not in excluded
                   and source.source_role in ("user", "assistant")
                   and source.occurred_at < query.current_time_utc
                   and (analysis.time_range is None or
                        analysis.time_range.start <= source.occurred_at < analysis.time_range.end)
                   and (analysis.time_mode != "known_at" or source.occurred_at <= analysis.at)]
        if not anchors:
            continue
        # Match original user wording first; assistant anchors still find
        # follow-ups or spelling variants whose answer uses the full topic.
        priority = max((matches(source.quote) and source.source_role == "user",
                        source.occurred_at) for source in anchors)
        supporting.setdefault(memory.request_id, set()).update(source.event_id for source in anchors)
        for source in anchors:
            if source.quote:
                supporting_quotes.setdefault(source.event_id, []).append(source.quote)
        if memory.request_id not in scopes or priority > scopes[memory.request_id]:
            scopes[memory.request_id] = priority
    ranked = sorted(scopes, key=lambda key: (scopes[key], key), reverse=True)
    partial = len(ranked) > DISCUSSION_MAX_SCOPES
    results, seen = [], set()
    for request_id in ranked[:DISCUSSION_MAX_SCOPES]:
        pairs = await service._io(
            service.storage.discussion_pairs, request_id=request_id,
            cited_ids=supporting[request_id], excluded_ids=excluded,
            time_range=analysis.time_range, captured_before=query.current_time_utc,
            known_at=analysis.at if analysis.time_mode == "known_at" else None,
            limit=7,
        )
        partial |= len(pairs) > 6
        for pair in pairs[:6]:
            try:
                q = await service.load_event(pair["user_event_id"], max_bytes=DISCUSSION_READ_BYTES)
                event = await service.load_event(pair["reply_event_id"], max_bytes=DISCUSSION_READ_BYTES)
            except (PersistenceError, OSError, ValueError):
                partial = True
                continue
            # Raw provenance remains authoritative; SQL adjacency cannot
            # authorize another project or a different captured conversation.
            if (q.project_id != query.project_id or event.project_id != query.project_id
                    or q.request_id != request_id or event.request_id != request_id
                    or q.conversation_id != event.conversation_id
                    or q.event_type != "user_message" or event.event_type != "assistant_message"
                    or q.event_id in excluded or event.event_id in excluded
                    or not all(e.occurred_at < query.current_time_utc and
                               (analysis.time_range is None or
                                analysis.time_range.start <= e.occurred_at < analysis.time_range.end)
                               and (analysis.time_mode != "known_at" or e.occurred_at <= analysis.at)
                               for e in (q, event))):
                continue
            q_text, text = q.payload.get("content"), event.payload.get("content")
            if not all(isinstance(value, str) and value.strip() for value in (q_text, text)):
                continue
            # A grounded summary may resolve a typo or name omitted in the
            # original. It can support only the exact pair it cites.
            if not (matches(q_text) or matches(text)
                    or {q.event_id, event.event_id} & supporting[request_id]):
                continue
            fingerprint = re.sub(r"[^\w]+", "", _discussion_normal(q_text))
            if fingerprint in seen:
                continue
            if len(results) >= DISCUSSION_MAX_EXCHANGES:
                return results, True
            seen.add(fingerprint)
            question = history_excerpt_bytes(q_text, 420, query=query.text,
                                             quotes=supporting_quotes.get(q.event_id, ()))
            answer = history_excerpt_bytes(text, 680, query=query.text,
                                           quotes=supporting_quotes.get(event.event_id, ()))
            partial |= question != q_text or answer != text
            results.append({
                "request_id": request_id, "user_event_id": q.event_id, "reply_event_id": event.event_id,
                "occurred_at": q.occurred_at.isoformat(),
                "question": question, "answer": answer,
            })
    return results, partial


def time_bounds(value):
    """An imprecise date denotes an interval, never a fabricated exact instant."""
    return value.bounds() if value is not None else None


def evidence_only(memory, analysis, now=None):
    if memory.layer != "m1":
        return False
    if analysis.time_mode == "unspecified":
        return True
    if memory.verification_state != "supported" or memory.state in {"corrected", "conflicted"}:
        return True
    if analysis.time_mode == "effective_at":
        if any(
            value and value.origin == "inferred" for value in (memory.valid_from, memory.valid_to)
        ):
            return True
        start, end = time_bounds(memory.valid_from), time_bounds(memory.valid_to)
        return (
            start is None
            or analysis.at < start[1]
            or (end is not None and analysis.at >= end[0])
            or (memory.state == "superseded" and end is None)
        )
    if analysis.time_mode == "current" and now is not None:
        start, end = time_bounds(memory.valid_from), time_bounds(memory.valid_to)
        if start and now < start[0] or end and now >= end[0]:
            return True
    return memory.state != "active"


def hybrid(memories, vectors, keyword, query_vector, tag, query, budgets):
    """Fuse each layer's vector and BM25 candidates by reciprocal rank."""
    eligible = {
        mid: m
        for mid, m in memories.items()
        if m.verification_state != "rejected"
        and (m.scope.kind == "global" or m.scope.project_id == query.project_id)
        and not (m.layer == "m2" and m.request_id == query.request_id)
        and not all(s.event_id in query.exclude_event_ids for s in m.sources)
    }
    cosine = {}
    if query_vector is not None:
        vector = np.asarray(query_vector, dtype=np.float32)
        if (
            vector.ndim != 1
            or not vector.size
            or not np.isfinite(vector).all()
            or not np.linalg.norm(vector)
        ):
            raise ValueError("INVALID_QUERY_EMBEDDING")
        vector = vector / np.linalg.norm(vector)
        for mid, row in vectors.items():
            if mid not in eligible or row["model_tag"] != tag or row["dimension"] != vector.size:
                continue
            if row["text_hash"] != digest(eligible[mid].text):
                continue
            stored = np.frombuffer(row["vector"], dtype=np.float32)
            if stored.size == vector.size and np.isfinite(stored).all():
                cosine[mid] = float(stored @ vector)
    scores, roots = {}, []
    for layer in ("m1", "m2"):
        vector_order = sorted(
            (mid for mid in cosine if eligible[mid].layer == layer),
            key=lambda mid: (-cosine[mid], mid),
        )[:budgets.vector_candidates_per_layer]
        keyword_order = [mid for mid in keyword.get(layer, []) if mid in eligible]
        fused = {}
        for kind, order in (("vector", vector_order), ("bm25", keyword_order)):
            for rank, mid in enumerate(order, 1):
                fused[mid] = fused.get(mid, 0) + 1 / (60 + rank)
                scores.setdefault(mid, {})[kind] = rank
        order = sorted(fused, key=lambda mid: (-fused[mid], mid))
        for rank, mid in enumerate(order, 1):
            scores[mid].update(fusion_rank=rank, vector_score=cosine.get(mid))
        roots.extend(order[:budgets.rerank_candidates_per_layer])
    return eligible, roots, scores


def relation_bundle(mid, memories, reverse, *, timeline=False):
    """Resolve current versions without injecting an unbounded chain of past moves."""
    found, todo = set(), [mid]
    while todo:
        current = todo.pop()
        if current in found or current not in memories:
            continue
        found.add(current)
        m = memories[current]
        todo.extend(m.related_memory_ids + m.supersedes + m.corrects + reverse.get(current, []))
        if m.conflict_group_id:
            todo.extend(
                other.memory_id
                for other in memories.values()
                if other.conflict_group_id == m.conflict_group_id
            )
    if timeline:
        return sorted(found)
    root = memories[mid]
    required = {mid, *root.related_memory_ids}
    required.update(
        other
        for other in found
        if memories[other].layer == "m1" and memories[other].state in {"active", "conflicted"}
    )
    return sorted(found & required)


def ranking_records(memories, record_ids):
    """Share evidence once while preserving distinct facts and version boundaries."""
    records, sources, source_keys = [], {}, {}
    for mid in sorted(record_ids):
        record = memories[mid].ranking_context()
        references = []
        for source in record.pop("sources"):
            compact = {key: source[key] for key in (
                "event_id", "source_role", "occurred_at", "sequence", "storage_state", "quote", "quote_truncated"
            ) if key in source}
            if source.get("quote") is None:
                compact["pointer"] = source["pointer"]
            if compact.get("storage_state") == "persisted":
                compact.pop("storage_state")
            if compact.get("quote_truncated") is False:
                compact.pop("quote_truncated")
            if compact.get("sequence") is None:
                compact.pop("sequence", None)
            # Pointer distinguishes independent evidence within the same event.
            identity = encode([source.get("pointer"), compact])
            if identity not in source_keys:
                reference = f"s{len(sources)}"
                source_keys[identity] = reference
                sources[reference] = compact
            reference = source_keys[identity]
            if reference not in references:
                references.append(reference)
        record["sources"] = references
        if record.get("value") == record.get("text"):
            record.pop("value", None)
        for reference in references:
            source = sources[reference]
            if not source.get("quote_truncated") and source.get("quote") == record.get("text"):
                record["text_source"] = reference
                record.pop("text")
                break
        for key in ("valid_from", "valid_to", "conflict_group_id", "supersedes", "corrects",
                    "related_memory_ids", "fact_key", "event_kind"):
            if record.get(key) in (None, [], ""):
                record.pop(key, None)
        if record.get("scope") == {"kind": "global", "project_id": None}:
            record.pop("scope")
        if record.get("sources_complete") is True:
            record.pop("sources_complete")
        if record.get("text_truncated") is False:
            record.pop("text_truncated")
        records.append(record)
    return records, sources


class Retriever:
    def __init__(self, service):
        self.service = service
        self.storage = service.storage
        graph = StateGraph(RecallState)
        summaries = {
            "analyze": lambda r: r,
            "retrieve": lambda r: {
                "revision": r["revision"],
                "fusion_order": r["primary"],
                "scores": r["scores"],
                "bundles": r["bundles"],
                "candidates": {
                    mid: r["memories"][mid]
                    for mid in set(m for group in r["bundles"].values() for m in group)
                },
                "index_coverage": r["index_coverage"],
                "degraded": r["degraded"],
                "history_candidate_ids": [e.event_id for e in r["anchors"]],
            },
            "rank": lambda r: r,
            "assemble": lambda r: r,
            "collect": lambda r: r,
            "skip": lambda r: r,
        }
        for name in ("analyze", "retrieve", "rank", "assemble", "collect", "skip"):
            graph.add_node(
                name,
                service.observer.node(
                    "memory.recall." + name, getattr(self, name), summaries[name]
                ),
            )
        def recall_path(state):
            analysis = state["analysis"]
            if not analysis.recall_needed:
                return "skip"
            if analysis.kind == "collection":
                return "collect"
            return "retrieve"

        graph.add_edge(START, "analyze")
        graph.add_conditional_edges(
            "analyze", recall_path,
            {"retrieve": "retrieve", "collect": "collect", "skip": "skip"},
        )
        graph.add_edge("collect", END)
        graph.add_edge("skip", END)
        graph.add_edge("retrieve", "rank")
        graph.add_edge("rank", "assemble")
        graph.add_edge("assemble", END)
        self.graph = graph.compile()

    def report_degradation(self, code, error):
        """Record handled failures without copying response values or exception messages."""
        details = {
            "code": code,
            "error_type": type(error).__name__,
            "error_code": getattr(error, "code", type(error).__name__),
        }
        if isinstance(error, ValidationError):
            details["error_code"] = "MODEL_RESPONSE_VALIDATION_FAILED"
            details["validation_errors"] = []
            for item in error.errors(include_input=False, include_url=False):
                issue = {"type": item["type"], "location": list(item["loc"])}
                if item["type"] == "time_reference_required":
                    mode = item["ctx"]["time_mode"]
                    issue.update(
                        field="at",
                        time_mode=mode,
                        reason=prompt_text.TIME_REFERENCE_REQUIRED.format(mode=mode),
                    )
                elif item["type"] == "at_timezone_required":
                    issue.update(field="at", reason=prompt_text.TIMEZONE_OFFSET_REQUIRED)
                details["validation_errors"].append(issue)
        elif isinstance(error, TimeoutError):
            details["error_code"] = "RECALL_TIMEOUT"
        elif (
            isinstance(error, ValueError)
            and error.args
            and isinstance(error.args[0], str)
            and error.args[0]
            in {
                "RERANK_INPUT_TOO_LARGE",
                "INVALID_RERANK_IDS",
                "DUPLICATE_HISTORY_EVENT",
                "INVALID_HISTORY_EVENT",
                "INVALID_HISTORY_TASK",
                "EMPTY_SELECTED_HISTORY",
                "UNEXPECTED_HISTORY",
                "UNRELATED_HISTORY",
            }
        ):
            details["error_code"] = error.args[0]
        self.service.observer.emit("memory.degraded", status="degraded", data=details)

    async def recall(self, query):
        state = {"query": query, "deadline": time.monotonic() + RECALL_TIMEOUT_SECONDS, "degraded": []}
        try:
            async with asyncio.timeout(RECALL_TIMEOUT_SECONDS):
                async for update in self.graph.astream(state, stream_mode="updates"):
                    for values in update.values():
                        state.update(values)
            return state["result"]
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.report_degradation("MEMORY_RECALL_UNAVAILABLE", error)
            analysis = state.get("analysis")
            dependency = analysis.dialogue_dependency if analysis else "none"
            return RecallResult(
                status="unavailable",
                history=History(
                    status="unavailable" if analysis and analysis.uses_external_history else "none",
                    reason=messages.MEMORY_READ_INCOMPLETE,
                ),
                degradations=["MEMORY_RECALL_UNAVAILABLE"],
                coverage={
                    "complete": False,
                    "dialogue_dependency": dependency,
                    "requires_history": bool(analysis and analysis.requires_task_selection),
                },
            )

    async def skip(self, state):
        analysis = state["analysis"]
        self.service.observer.emit("memory.recall.skipped", data={
            "reason": analysis.recall_reason, "recall_needed": False,
        })
        return {"result": RecallResult(status="empty", coverage={
            "complete": True, "recall_needed": False, "recall_reason": analysis.recall_reason,
            "query_kind": analysis.kind, "dialogue_dependency": analysis.dialogue_dependency,
            "requires_history": False,
        })}

    async def collect(self, state):
        query, analysis = state["query"], state["analysis"]
        collection = await self.service._io(
            self.storage.collection, analysis.time_range, analysis.task_status,
            target=analysis.collection_target, exclude_request_id=query.request_id,
        )
        degraded = list(state["degraded"])
        if analysis.time_range is not None and not collection["display_complete"]:
            degraded.append("COLLECTION_PREVIEW_LIMIT")
        if not collection["complete"]:
            degraded.append("COLLECTION_INCOMPLETE")
        if any(
            event.request_id != query.request_id
            and event.event_type in {"user_message", "assistant_message", "task_result"}
            and analysis.time_range is not None
            and analysis.time_range.start <= event.occurred_at < analysis.time_range.end
            and (analysis.collection_target != "tasks" or event.event_type == "task_result")
            for event, *_ in self.service._pending.values()
        ):
            collection["complete"] = False
            collection["reason"] = "raw_writes_pending"
            degraded.append("COLLECTION_RAW_WRITES_PENDING")
        return {"result": RecallResult(
            status="degraded" if degraded else "ok",
            collection=collection,
            degradations=degraded,
            query_time_basis={
                "mode": analysis.time_mode,
                "at": analysis.at.isoformat() if analysis.at else None,
                "timezone": query.timezone,
                "current_time_utc": query.current_time_utc.isoformat(),
            },
            coverage={
                "complete": not degraded,
                "recall_needed": True,
                "recall_reason": analysis.recall_reason,
                "search_text": analysis.search_text,
                "query_kind": analysis.kind,
                "dialogue_dependency": analysis.dialogue_dependency,
                "requires_history": False,
                "pending_events": len(self.service._pending),
                "visibility": "committed_snapshot",
            },
        )}

    async def call(self, state, role, instruction, inputs, schema):
        model = self.service.rerank_model if role == "memory_rerank" else self.service.model
        remaining = min(state["deadline"] - time.monotonic() - 1.5,
                        RERANK_TIMEOUT_SECONDS if role == "memory_rerank" else 15)
        if remaining <= 0:
            raise TimeoutError("RECALL_DEADLINE")
        deadline = time.monotonic() + remaining
        request = ModelRequest(
            role=role,
            system_instruction=MEMORY_SYSTEM,
            task_instruction=instruction,
            input_data=inputs,
            output_schema=schema.model_json_schema(),
            max_output_tokens=RERANK_MAX_OUTPUT_TOKENS if role == "memory_rerank" else 4096,
            timeout_seconds=remaining,
        )
        async with asyncio.timeout(remaining):
            for attempt in range(1 if role == "memory_rerank" else 2):
                try:
                    response = await model.generate(
                        replace(request, timeout_seconds=max(0, deadline - time.monotonic()))
                    )
                    return schema.model_validate(response.payload)
                except ModelCallError as error:
                    if role == "memory_rerank" or attempt or error.code != "MODEL_RESPONSE_TRUNCATED":
                        raise
                    expanded = expanded_output_budget(request.max_output_tokens, model)
                    if expanded <= request.max_output_tokens:
                        raise
                    self.service.observer.emit(
                        "model.output_budget_expanded",
                        data={"model_role": role, "previous_budget": request.max_output_tokens,
                              "max_output_tokens": expanded, "next_attempt": 2},
                    )
                    request = replace(
                        request, max_output_tokens=expanded,
                        task_instruction=instruction + TRUNCATION_REPAIR,
                    )

    async def analyze(self, state):
        query = state["query"]
        degraded = list(state["degraded"])
        scope = recall_scope(query.text)
        discuss_subject = (scope is None or scope.kind != "collection") and (
            query.discussion_review or (scope is not None and scope.kind == "detail")
        )
        try:
            analysis = await self.call(
                state,
                "memory_query",
                QUERY + ("\n回顾讨论主题使用 kind=detail，entities 仅填具体主题；日期仍限制讨论范围。" if discuss_subject else ""),
                {
                    "text": query.text,
                    "timezone": query.timezone,
                    "current_time_utc": query.current_time_utc.isoformat(),
                    "time_constraint": query.time_constraint.model_dump(mode="json")
                    if query.time_constraint
                    else None,
                    "project_id": query.project_id,
                    "current_task_messages": query.current_task_messages,
                    **({"bound_delivery": query.bound_delivery} if query.bound_delivery else {}),
                },
                QueryAnalysis,
            )
            if analysis.dialogue_dependency == "current_task" and not query.current_task_messages:
                raise ValueError("CURRENT_TASK_CONTEXT_MISSING")
        except Exception as error:
            self.report_degradation("QUERY_ANALYSIS_FAILED", error)
            analysis = QueryAnalysis(search_text=query.text, time_mode="unspecified")
            degraded.append("QUERY_ANALYSIS_FAILED")
        if discuss_subject:
            analysis = analysis.model_copy(update={
                "kind":"detail","recall_needed":True,"dialogue_dependency":"needed",
                "requires_task_selection":False,
            })
        if query.time_constraint:
            analysis = analysis.model_copy(update={"time_range": query.time_constraint, "recall_needed": True})
        elif (
            query.bound_delivery and analysis.dialogue_dependency == "current_task"
            and analysis.kind == "relevance" and not analysis.needed_fact_keys
            and analysis.time_range is None
            and analysis.time_mode in {"current", "unspecified"}
        ):
            analysis = analysis.model_copy(update={
                "recall_needed": False, "recall_reason": "bound_delivery_and_current_task",
            })
        return {"analysis": analysis, "discussion_search": discuss_subject, "degraded": degraded}

    async def retrieve(self, state):
        query, analysis = state["query"], state["analysis"]
        degraded = list(state["degraded"])
        vector, tag = None, None
        remaining = min(state["deadline"] - time.monotonic() - 1.5, 8)

        async def query_embedding():
            try:
                async with asyncio.timeout(max(0, remaining)):
                    values, model_tag = await self.service.embed([analysis.search_text])
                    return values[0], model_tag, True
            except Exception:
                return None, None, False

        known_at = analysis.at if analysis.time_mode == "known_at" else None
        budgets = self.service.budgets
        snapshot_args = (analysis.search_text, known_at, budgets.bm25_candidates_per_layer)
        # The lexical/database snapshot and query-vector computation are
        # independent. Overlap them, then check that no writer changed the
        # snapshot during the embedding (including embedding invalidation).
        embed_task = asyncio.create_task(query_embedding())
        snapshot_task = asyncio.create_task(self.service._io(
            self.storage.retrieval_snapshot_with_generation, *snapshot_args,
        ))
        try:
            (vector, tag, embedded), (snapshot, generation) = await asyncio.gather(
                embed_task, snapshot_task,
            )
        finally:
            for pending in (embed_task, snapshot_task):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(embed_task, snapshot_task, return_exceptions=True)
        if not embedded:
            degraded.append("VECTOR_RECALL_UNAVAILABLE")
        if not await self.service._io(self.storage.retrieval_generation_matches, generation):
            # Equivalent to the old serial order if a concurrent derivation,
            # index rebuild, or model identity change happened along the way.
            snapshot = await self.service._io(self.storage.retrieval_snapshot, *snapshot_args)
            self.service.observer.emit("memory.recall.snapshot_refreshed")
        revision, memories, vectors, keyword, coverage = snapshot
        if not coverage["bm25_available"]:
            degraded.append("BM25_RECALL_UNAVAILABLE")
            if vector is None:
                raise RuntimeError("BOTH_RECALL_BRANCHES_UNAVAILABLE")
        if vector is not None:
            dimensions = {row["dimension"] for row in vectors.values() if row["model_tag"] == tag}
            if dimensions and dimensions != {len(vector)}:
                await self.service._io(self.storage.invalidate_vectors, tag, force=True)
                degraded.append("EMBEDDING_DIMENSION_CHANGED")
                vectors = {}
        try:
            eligible, roots, scores = await self.service._io(
                hybrid, memories, vectors, keyword, vector, tag, query, budgets
            )
        except ValueError:
            if not coverage["bm25_available"]:
                raise RuntimeError("BOTH_RECALL_BRANCHES_UNAVAILABLE") from None
            eligible, roots, scores = await self.service._io(
                hybrid, memories, vectors, keyword, None, None, query, budgets
            )
            degraded.append("INVALID_QUERY_EMBEDDING")
        if analysis.kind == "facts" and analysis.time_mode == "current":
            # Personal facts are answered from m1; m2 is a fallback when no m1 was retrieved.
            # Keep version/conflict bundles so preference changes remain visible.
            fact_roots = [mid for mid in roots if eligible[mid].layer == "m1"]
            if fact_roots:
                roots = fact_roots
        if vector is not None and any(mid not in vectors for mid in eligible):
            degraded.append("VECTOR_INDEX_INCOMPLETE")
        reverse = {}
        for mid, memory in eligible.items():
            # m2 links to m1; adding every other event to an m1 would flood context.
            for old in memory.supersedes + memory.corrects:
                reverse.setdefault(old, []).append(mid)
        bundles, primary, unique = {}, [], set()
        for mid in roots:
            bundle = relation_bundle(
                mid, eligible, reverse, timeline=analysis.time_mode == "timeline"
            )
            extra = set(bundle) - unique
            if len(unique | extra) > budgets.rerank_max_records:
                degraded.append("CANDIDATE_BUDGET_LIMIT")
                continue
            primary.append(mid)
            bundles[mid] = bundle
            unique.update(extra)
        anchors = []
        if analysis.uses_external_history:
            recent = await self.service.recent(query, analysis)
            # Retrieved evidence may predate the recent window. Give its actual
            # sources admission priority, then fill unused slots with recent clues.
            known_ids = set(query.exclude_event_ids)
            for mid in primary:
                for source in eligible[mid].sources:
                    if len(anchors) >= 24:
                        break
                    if source.event_id in known_ids or source.event_id in query.exclude_event_ids:
                        continue
                    try:
                        event = await self.service.load_event(source.event_id)
                        known_ids.add(source.event_id)
                        if _history_visible(event, query, analysis):
                            anchors.append(event)
                    except Exception:
                        degraded.append("HISTORY_SOURCE_UNAVAILABLE")
            for event in recent:
                if len(anchors) >= 24:
                    break
                if event.event_id not in known_ids and _history_visible(event, query, analysis):
                    anchors.append(event)
                    known_ids.add(event.event_id)
        return {
            "revision": revision,
            "memories": eligible,
            "primary": primary,
            "bundles": bundles,
            "scores": scores,
            "index_coverage": coverage,
            "anchors": anchors,
            "degraded": list(dict.fromkeys(degraded)),
        }

    async def rank(self, state):
        primary, analysis = state["primary"], state["analysis"]
        degraded = list(state["degraded"])
        if not primary and (not analysis.uses_external_history or not state["anchors"]):
            if analysis.dialogue_dependency == "needed":
                return {"ranking": Ranking(
                    ranking=[], history_status="unavailable", history_reason=messages.HISTORY_LINK_UNVERIFIED,
                )}
            return {"ranking": Ranking(ranking=[])}
        records = {mid for bundle in state["bundles"].values() for mid in bundle}
        history_quotes = _history_quotes(
            (state["memories"][mid] for mid in sorted(records)),
            {event.event_id for event in state["anchors"]},
        )
        anchors = [
            {
                "event_id": e.event_id,
                "request_id": e.request_id,
                "event_type": e.event_type,
                "occurred_at": e.occurred_at.isoformat(),
                "payload_preview": history_payload_preview(
                    e.payload, query=state["query"].text, quotes=history_quotes.get(e.event_id, ()),
                ),
            }
            for e in state["anchors"]
        ]
        records_input, sources = ranking_records(state["memories"], records)
        analysis_input = analysis.model_dump(
            mode="json", exclude_none=True, exclude_defaults=True,
            exclude={"recall_needed", "recall_reason", "collection_target", "task_status"},
        )
        if analysis_input.get("search_text") == state["query"].text:
            analysis_input.pop("search_text")
        inputs = {
            "query": state["query"].text,
            "current_request_id": state["query"].request_id,
            "current_task_messages": state["query"].current_task_messages,
            "analysis": analysis_input,
            "primary_ids": list(primary),
            "memories": records_input,
            "sources": sources,
            "history_candidates": anchors,
        }
        # Bound the whole request, including raw locating clues, not just memories.
        input_budget = self.service.budgets.rerank_input_bytes
        primary = list(primary)
        while len(encode(inputs).encode()) > input_budget and primary:
            # Preserve original fusion order among retained roots. Remove repeated
            # assistant background before a distinct new user observation.
            removed = next((mid for mid in reversed(primary)
                            if state["memories"][mid].anchor_source().source_role != "user"),
                           primary[-1])
            primary.remove(removed)
            records = {mid for root in primary for mid in state["bundles"][root]}
            inputs["primary_ids"] = primary
            inputs["memories"], inputs["sources"] = ranking_records(state["memories"], records)
            degraded.append("RERANK_INPUT_BUDGET_LIMIT")
        while len(encode(inputs).encode()) > input_budget and inputs["history_candidates"]:
            inputs["history_candidates"].pop()
            degraded.append("HISTORY_CANDIDATE_BUDGET_LIMIT")
        self.service.observer.emit("memory.rerank.input", data={
            "primary_count": len(primary), "record_count": len(inputs["memories"]),
            "source_count": len(inputs["sources"]), "input_bytes": len(encode(inputs).encode()),
        })
        allowed_event_ids = {item["event_id"] for item in inputs["history_candidates"]}
        rank_instruction = RERANK + (
            prompt_text.RERANK_NO_HISTORY
            if analysis.dialogue_dependency in {"none", "current_task"} and not allowed_event_ids
            else prompt_text.RERANK_HISTORY
        )
        try:
            if len(encode(inputs).encode()) > input_budget:
                raise ValueError("RERANK_INPUT_TOO_LARGE")
            rank_state = {**state, "deadline": min(
                state["deadline"], time.monotonic() + RERANK_TIMEOUT_SECONDS + 1.5,
            )}
            ranking = await self.call(rank_state, "memory_rerank", rank_instruction, inputs, Ranking)
            if not set(ranking.selected_event_ids) <= allowed_event_ids:
                self.service.observer.emit("memory.rerank.selection_repair", data={
                    "invalid_event_count": len(set(ranking.selected_event_ids) - allowed_event_ids),
                })
                # Source-table IDs are evidence locators, not additional choices.
                # Ask for a bounded correction; never silently accept unseen IDs.
                ranking = await self.call(
                    rank_state, "memory_rerank", rank_instruction + prompt_text.HISTORY_SELECTION_REPAIR,
                    inputs, Ranking,
                )
            requested = set(primary)
            returned = {r.memory_id for r in ranking.ranking}
            omitted = requested - returned
            missing_count = len(omitted)
            # Allow exactly one omission only when at least 90% are ranked,
            # and keep the full fallback for an omitted fusion leader or named fact.
            if (
                len(returned) != len(ranking.ranking)
                or not returned <= requested
                or (missing_count and (
                    missing_count != 1 or len(requested) < 10
                    or bool(omitted.intersection(primary[:3]))
                    or any(
                        state["memories"][related].fact_key in analysis.needed_fact_keys
                        for mid in omitted for related in state["bundles"][mid]
                    )
                ))
            ):
                raise ValueError("INVALID_RERANK_IDS")
            events = {e.event_id: e for e in state["anchors"] if e.event_id in allowed_event_ids}
            if len(set(ranking.selected_event_ids)) != len(ranking.selected_event_ids):
                raise ValueError("DUPLICATE_HISTORY_EVENT")
            if not set(ranking.selected_event_ids) <= events.keys():
                raise ValueError("INVALID_HISTORY_EVENT")
            selected_tasks = {events[eid].request_id for eid in ranking.selected_event_ids}
            if set(ranking.related_request_ids) != selected_tasks:
                raise ValueError("INVALID_HISTORY_TASK")
            if ranking.history_status == "selected" and not selected_tasks:
                raise ValueError("EMPTY_SELECTED_HISTORY")
            if ranking.history_status != "selected" and ranking.selected_event_ids:
                raise ValueError("UNEXPECTED_HISTORY")
            if not analysis.uses_external_history and ranking.history_status != "none":
                raise ValueError("UNRELATED_HISTORY")
            if missing_count:
                degraded.append("RERANK_PARTIAL_UNVERIFIED")
                self.service.observer.emit("memory.rerank.partial", data={
                    "returned": len(returned), "requested": len(requested),
                })
        except Exception as error:
            self.report_degradation("RERANK_FAILED_FUSION_ORDER", error)
            # Preserve the existing fused order and label it; no invented precision.
            ranking = Ranking(
                ranking=[],
                history_status=(
                    "unavailable" if analysis.dialogue_dependency == "needed" else "none"
                ),
                history_reason=messages.HISTORY_LINK_UNVERIFIED,
            )
            degraded.append("RERANK_FAILED_FUSION_ORDER")
        return {"ranking": ranking, "degraded": degraded, "primary": primary}

    async def assemble(self, state):
        budgets = self.service.budgets
        query, analysis, ranking = state["query"], state["analysis"], state["ranking"]
        memories, scores = state["memories"], state["scores"]
        degraded = list(state["degraded"])
        ranked = [
            (r.memory_id, r.relevance, index)
            for index, r in enumerate(ranking.ranking, 1)
            if r.relevance != "irrelevant"
        ]
        if "RERANK_FAILED_FUSION_ORDER" in degraded:
            # A failed semantic ranking cannot be replaced by exact slot-name
            # or token matching. Keep the bounded, scope-filtered coarse results;
            # consumers must verify relevance against their original sources.
            ranked = [(mid, "unverified", None) for mid in state["primary"]]
        m1, m2, included, used = [], [], set(), 0
        memory_groups = []
        root_counts = {"m1": 0, "m2": 0}
        memory_budget = budgets.detail_memory_bytes if analysis.kind == "detail" else budgets.memory_bytes
        root_limits = {
            "m1": budgets.facts_context_max_m1 if analysis.kind == "facts" else budgets.context_max_m1,
            "m2": budgets.context_max_m2,
        }
        if "RERANK_FAILED_FUSION_ORDER" not in degraded:
            # Rank relevance, then pack distinct user evidence before verbose
            # assistant guidance. Sorting is stable within each category. Do not
            # rewrite the agreed fusion order on rerank failure.
            ranked.sort(key=lambda row: (
                row[1] != "relevant",
                memories[row[0]].anchor_source().source_role != "user",
            ))
        omissions = set()
        if "RERANK_PARTIAL_UNVERIFIED" in degraded and "RERANK_FAILED_FUSION_ORDER" not in degraded:
            returned = {r.memory_id for r in ranking.ranking}
            # Never assign a model relevance or rank to an omitted candidate.
            omissions = set(state["primary"]) - returned
            ranked.extend((mid, "unverified", None) for mid in state["primary"] if mid in omissions)
        for mid, relevance, rank in ranked:
            layer = memories[mid].layer
            if root_counts[layer] >= root_limits[layer]:
                degraded.append("CONTEXT_BUDGET_LIMIT")
                continue
            extra = [related for related in state["bundles"][mid] if related not in included]
            hits = []
            for related in extra:
                score = scores.get(related, scores[mid])
                hits.append(
                    MemoryHit(
                        memory=memories[related],
                        relevance=relevance,
                        fusion_rank=score["fusion_rank"],
                        rerank_rank=rank,
                        vector_score=score.get("vector_score"),
                        bm25_rank=score.get("bm25"),
                        evidence_only=mid in omissions or evidence_only(
                            memories[related], analysis, query.current_time_utc
                        ),
                    )
                )
            size = len(
                encode(
                    [h.context() for h in hits]
                ).encode()
            )
            # Enumeration needs room for raw interaction previews, not just top-k summaries.
            if used + size > memory_budget:
                degraded.append("CONTEXT_BUDGET_LIMIT")
                continue
            for hit in hits:
                projected = hit.memory.context()
                if (projected.get("text_truncated") or not projected["sources_complete"]
                        or any(s["quote_truncated"] for s in projected["sources"])):
                    degraded.append("MEMORY_CONTEXT_TRUNCATED")
            for hit in hits:
                (m1 if hit.memory.layer == "m1" else m2).append(hit)
            if hits:
                memory_groups.append({hit.memory.memory_id for hit in hits})
            included.update(extra)
            used += size
            root_counts[layer] += 1
        if "RERANK_FAILED_FUSION_ORDER" in degraded:
            m1.sort(key=lambda hit: hit.fusion_rank)
            m2.sort(key=lambda hit: hit.fusion_rank)
        history_messages = []
        history_originals, history_quotes = {}, {}
        if ranking.history_status == "selected":
            events = {e.event_id: e for e in state["anchors"]}
            selected = sorted(
                (events[eid] for eid in ranking.selected_event_ids), key=lambda e: e.occurred_at
            )
            history_quotes = _history_quotes(
                (memories.get(mid) for mid, _, _ in ranked),
                {event.event_id for event in selected},
            )
            for event in selected:
                text = event.payload.get("content") or encode(
                    {k: v for k, v in event.payload.items() if k != "context"}
                )
                history_originals[event.event_id] = text
                excerpt = history_excerpt(text, 2400, query=query.text,
                                          quotes=history_quotes.get(event.event_id, ()))
                message = {
                    "event_id": event.event_id,
                    "request_id": event.request_id,
                    "content": excerpt,
                    "truncated": excerpt != text,
                    "occurred_at": event.occurred_at.isoformat(),
                }
                source = await self.service.source_ref(
                    event,
                    "/payload/content"
                    if isinstance(event.payload.get("content"), str)
                    else "/payload",
                    "",  # The event locator is sufficient for a multi-span excerpt.
                )
                message["role"] = source.source_role
                message["source"] = source.model_dump(mode="json")
                # The body already carries this excerpt; retain its locator only.
                if isinstance(event.payload.get("content"), str):
                    message["source"].pop("quote", None)
                history_messages.append(message)
            history_messages = fit_history_messages(
                history_messages, 11 * 1024, query=query.text,
                originals=history_originals, cited_quotes=history_quotes,
            )
            used += len(encode(history_messages).encode())
        history_status = ranking.history_status
        all_history_events = len(history_messages) == len(ranking.selected_event_ids)
        history_complete = all_history_events and not any(
            message["truncated"] for message in history_messages
        )
        if history_status == "selected" and not history_complete:
            degraded.append("HISTORY_BUDGET_LIMIT")
        history = History(
            status=history_status,
            reason=ranking.history_reason,
            messages=history_messages,
            complete=history_complete,
        )
        details, detail_status = [], None
        detail_priority = []
        if analysis.kind == "detail" and time.monotonic() < state["deadline"]:
            # Summary bodies and source locators have different budgets. A relevant
            # summary that does not fit must still lead us to its original evidence.
            source_memories = [
                memories[related]
                for mid, _, _ in ranked
                if memories[mid].layer == "m2" and mid not in omissions
                for related in state["bundles"][mid]
            ]
            source_memories.extend(hit.memory for hit in m1 if not (omissions and hit.relevance == "unverified"))
            refs, seen_sources = [], set()
            # Give each ranked record a source before taking additional sources
            # from a dense summary. A single record must not consume every locator.
            source_groups = []
            for memory in source_memories:
                anchor = memory.anchor_source()
                others = sorted((s for s in memory.sources if s != anchor), key=lambda s: (
                    s.source_role != "user", -(s.sequence or 0),
                ))
                source_groups.append([anchor, *others])
            for source_group in zip_longest(*source_groups):
                for source in source_group:
                    if source is None:
                        continue
                    identity = (source.event_id, source.pointer)
                    if identity not in seen_sources:
                        seen_sources.add(identity)
                        refs.append(source)
            if len(refs) > budgets.detail_max_sources:
                degraded.append("DETAIL_SOURCE_BUDGET_LIMIT")
            scope_task = (
                ranking.related_request_ids[0] if len(ranking.related_request_ids) == 1 else None
            )
            detail_range = analysis.time_range
            if analysis.time_mode == "known_at":
                end = analysis.at + timedelta(microseconds=1)
                detail_range = TimeRange(
                    start=detail_range.start
                    if detail_range
                    else datetime.min.replace(tzinfo=timezone.utc),
                    end=min(detail_range.end, end) if detail_range else end,
                )
            result = await self.service.search_details(
                DetailQuery(
                    text=analysis.search_text,
                    exclude_event_ids=query.exclude_event_ids,
                    sources=refs[:budgets.detail_max_sources],
                    request_id=scope_task,
                    time_range=detail_range,
                    conversation_id=query.conversation_id
                    if not refs and not scope_task and not analysis.time_range
                    else None,
                )
            )
            detail_status = result.status
            detail_hits = list(result.hits)
            # Only successfully read anchors are already covered. Omitted or
            # unavailable locators can still be found by bounded task expansion.
            reference_ids = {hit.source.event_id for hit in result.hits}
            words = set(terms(analysis.search_text)) - FALLBACK_STOP_WORDS
            direct_details = sorted(
                result.hits,
                key=lambda hit: (
                    hit.source.source_role == "user",
                    len(words & set(terms(hit.text))),
                    hit.source.occurred_at,
                    hit.source.sequence or 0,
                ),
                reverse=True,
            )
            priority_details = []
            bridge_details = []
            # A summary can cite an earlier turn while its missing detail lives in
            # a later turn of that same task. Expand only positively selected tasks.
            scopes = list(
                dict.fromkeys(
                    [
                        *ranking.related_request_ids,
                        *(
                            memories[mid].request_id
                            for mid, relevance, _ in ranked
                            if memories[mid].layer == "m2"
                        ),
                    ]
                )
            )
            scopes = [scope for scope in scopes if scope != query.request_id]
            if len(scopes) > budgets.detail_max_tasks:
                degraded.append("DETAIL_SCOPE_BUDGET_LIMIT")
            for scope in scopes[:budgets.detail_max_tasks]:
                if time.monotonic() >= state["deadline"]:
                    detail_status = "partial"
                    break
                expanded = await self.service.search_details(
                    DetailQuery(
                        # Replies can omit the entity and query vocabulary entirely.
                        # The verified task boundary supplies the search scope.
                        text="",
                        view=analysis.detail_view,
                        exclude_event_ids=query.exclude_event_ids,
                        request_id=scope,
                        time_range=detail_range,
                    )
                )
                detail_hits.extend(expanded.hits)
                novel_user_hits = [
                    hit
                    for hit in expanded.hits
                    if hit.source.event_id not in reference_ids and hit.source.source_role == "user"
                ]
                if novel_user_hits:
                    novel_user_hits.sort(
                        key=lambda hit: (hit.source.occurred_at, hit.source.sequence or 0)
                    )
                    anchor = max(
                        range(len(novel_user_hits)),
                        key=lambda index: len(words & set(terms(novel_user_hits[index].text))),
                    )
                    # Follow-up replies often carry the requested value without
                    # repeating the subject. Keep adjacent user evidence together.
                    neighbors = novel_user_hits[max(0, anchor - 1) : anchor + 2]
                    priority_details.extend(neighbors)
                    first = neighbors[0].source.sequence
                    last = neighbors[-1].source.sequence
                    for hit in expanded.hits:
                        sequence = hit.source.sequence
                        if (
                            hit.source.source_role == "assistant"
                            and first is not None
                            and last is not None
                            and sequence is not None
                            and first < sequence < last
                        ):
                            preview = hit.text[:600]
                            bridge_details.append(
                                hit.model_copy(
                                    update={
                                        "text": preview,
                                        "source": hit.source if hit.source.quote is None
                                        else hit.source.model_copy(update={"quote": preview}),
                                        "truncated": hit.truncated or preview != hit.text,
                                    }
                                )
                            )
                if expanded.status != "complete":
                    detail_status = expanded.status
            detail_hits.sort(
                key=lambda hit: (
                    hit.source.event_id not in reference_ids and hit.source.source_role == "user",
                    len(words & set(terms(hit.text))),
                ),
                reverse=True,
            )
            seen_details = set()
            for hit in [*direct_details, *priority_details, *bridge_details, *detail_hits]:
                identity = (hit.source.event_id, hit.source.pointer)
                if identity in seen_details:
                    continue
                seen_details.add(identity)
                size = len(encode(hit.context()).encode())
                if used + size > budgets.detail_context_bytes:
                    degraded.append("DETAIL_BUDGET_LIMIT")
                    continue
                details.append(hit)
                detail_priority.append(identity)
                used += size
                if hit.truncated:
                    degraded.append("DETAIL_CONTEXT_TRUNCATED")
            details.sort(key=lambda hit: (hit.source.occurred_at, hit.source.sequence or 0))
            if detail_status != "complete":
                degraded.append("DETAIL_SEARCH_" + detail_status.upper())
        exchanges = []
        if state.get("discussion_search"):
            try:
                async with asyncio.timeout(max(0, min(5, state["deadline"] - time.monotonic()))):
                    exchanges, partial = await discussion_exchanges(self.service, query, analysis, memories)
                if partial:
                    degraded.append("DISCUSSION_EVIDENCE_PARTIAL")
            except (TimeoutError, PersistenceError, OSError, ValueError) as error:
                self.report_degradation("DISCUSSION_EVIDENCE_UNAVAILABLE", error)
                degraded.append("DISCUSSION_EVIDENCE_UNAVAILABLE")
        coverage = {
            "complete": not degraded,
            "recall_needed": analysis.recall_needed,
            "recall_reason": analysis.recall_reason,
            "search_text": analysis.search_text,
            "query_kind": analysis.kind,
            "dialogue_dependency": analysis.dialogue_dependency,
            "requires_history": analysis.requires_task_selection,
            "detail_status": detail_status,
            **({"detail_view": analysis.detail_view} if analysis.kind == "detail" else {}),
            "pending_events": len(self.service._pending),
            "visibility": "committed_snapshot_plus_selected_raw_events",
            "relation_mode": "timeline"
            if analysis.time_mode == "timeline"
            else "matched_and_current_versions",
            "index": state["index_coverage"],
            "evidence_selection": {
                "ranked": len(ranked),
                "retained": sum(mid in included for mid, _, _ in ranked),
            },
        }
        result = RecallResult(
            status="degraded"
            if degraded
            else ("ok" if m1 or m2 or details or history_messages or exchanges else "empty"),
            m1=m1,
            m2=m2,
            details=details,
            discussion_exchanges=exchanges,
            history=history,
            related_request_ids=ranking.related_request_ids if history_status == "selected" else [],
            snapshot_revision=state["revision"],
            query_time_basis={
                "mode": analysis.time_mode,
                "at": analysis.at.isoformat() if analysis.at else None,
                "timezone": query.timezone,
                "current_time_utc": query.current_time_utc.isoformat(),
            },
            degradations=list(dict.fromkeys(degraded)),
            coverage=coverage,
        )
        # Account for the actual envelope. A small overflow must not erase every
        # recalled fact and source. Keep the highest-priority raw details; memory
        # timeline groups are removed together so successors never stand alone.
        while len(encode(result.context()).encode()) > budgets.context_bytes and detail_priority:
            identity = detail_priority.pop()
            result = result.model_copy(
                update={
                    "details": [
                        hit
                        for hit in result.details
                        if (hit.source.event_id, hit.source.pointer) != identity
                    ],
                    "status": "degraded",
                    "degradations": list(
                        dict.fromkeys([*result.degradations, "CONTEXT_BUDGET_LIMIT"])
                    ),
                }
            )
        while len(encode(result.context()).encode()) > budgets.context_bytes and memory_groups:
            removed = memory_groups.pop()
            result = result.model_copy(
                update={
                    layer: [
                        hit for hit in getattr(result, layer) if hit.memory.memory_id not in removed
                    ]
                    for layer in ("m1", "m2")
                }
                | {
                    "status": "degraded",
                    "degradations": list(
                        dict.fromkeys([*result.degradations, "CONTEXT_BUDGET_LIMIT"])
                    ),
                }
            )
        if len(encode(result.context()).encode()) > budgets.context_bytes and result.history.messages:
            result = result.model_copy(update={
                "history": result.history.model_copy(update={"complete": False}),
                "status": "degraded",
                "coverage": {**result.coverage, "complete": False},
                "degradations": list(dict.fromkeys([*result.degradations, "HISTORY_BUDGET_LIMIT"])),
            })
            overflow = len(encode(result.context()).encode()) - budgets.context_bytes
            result = result.model_copy(update={
                "history": result.history.model_copy(update={
                    "messages": fit_history_messages(
                        result.history.messages,
                        len(encode(result.history.messages).encode()) - overflow,
                        query=query.text, originals=history_originals, cited_quotes=history_quotes,
                    ),
                }),
            })
        while len(encode(result.context()).encode()) > budgets.context_bytes and result.discussion_exchanges:
            result = result.model_copy(update={
                "discussion_exchanges": result.discussion_exchanges[:-1],
                "status": "degraded",
                "degradations": list(dict.fromkeys([*result.degradations, "DISCUSSION_EVIDENCE_PARTIAL"])),
            })
        if result.degradations and result.coverage["complete"]:
            result = result.model_copy(update={"coverage": {**result.coverage, "complete": False}})
        retained = {hit.memory.memory_id for hit in (*result.m1, *result.m2)}
        result.coverage["evidence_selection"]["retained"] = sum(
            mid in retained for mid, _, _ in ranked
        )
        return {"result": result}
