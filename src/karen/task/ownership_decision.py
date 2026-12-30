"""Validate model-proposed task connections without routing or mutating tasks."""
import re
from dataclasses import dataclass

from .ownership import Ownership, adjudicate


@dataclass(frozen=True)
class Candidate:
    task_id: str
    score: int
    exchanges: tuple[dict, ...]
    original: tuple


def _verbatim(quote, *sources):
    return sum(c.isalnum() for c in quote) >= 2 and any(quote in s for s in sources)


def _words(value):
    return "".join(c for c in value.casefold() if c.isalnum())


def _short_echo(quote, request_words):
    # CJK characters and contiguous Latin words count as units. A repeated
    # full proposition can genuinely identify a continuation, so only reject
    # short echoes here; the router still judges the actual semantic link.
    units = re.findall(r"[a-z0-9]+|[^\W_]", quote.casefold())
    return len(units) <= 4 and _words(quote) in request_words


def decide(decision, text, candidates: list[Candidate]):
    """Check the candidate, shown evidence and original pair, not semantic truth."""
    visible = [(c.score, {e["answer_index"] for e in c.exchanges}) for c in candidates]
    # Only candidates actually compared by the router may affect a grounded
    # result. An unshown lexical score cannot contradict visible evidence.
    result = adjudicate(decision, visible)
    if result.outcome != "attach":
        if decision.history_owner is not None and result.reason in {
            "unknown_candidate", "invalid_evidence",
        }:
            return Ownership("clarify", result.reason)
        return result
    if decision.history_basis not in ("direct", "scope", "result"):
        return Ownership("clarify", "missing_basis")
    candidate = candidates[result.slot]
    connections = decision.history_connections
    if sorted(c.answer_index for c in connections) != list(result.answer_indices):
        return Ownership("clarify", "missing_connection")
    shown = {e["answer_index"]: e for e in candidate.exchanges}
    request_words = _words(text)
    for c in connections:
        i = c.answer_index
        if not 1 <= i < len(candidate.original):
            return Ownership("clarify", "stale_connection")
        q, a = candidate.original[i-1:i+1]
        e = shown[i]
        if (
            (q.role, a.role) != ("user", "assistant")
            or not _verbatim(c.input_quote, text)
            or not _verbatim(c.prior_quote, e["question"], e["answer"])
            or not _verbatim(c.prior_quote, q.content, a.content)
            or (decision.history_basis == "result" and not (
                _verbatim(c.prior_quote, e["answer"]) and _verbatim(c.prior_quote, a.content)
            ))
        ):
            return Ownership("clarify", "unverified_quote")
    # A short repeated name or generic word is not a connection by itself.
    # This check does not require lexical overlap or validate semantic truth.
    if all(_short_echo(c.prior_quote, request_words) for c in connections):
        return Ownership("clarify", "echo_only_connection")
    return result
