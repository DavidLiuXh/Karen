"""Collect bounded, original task evidence for one ownership decision.

Retrieval suggests sources. It never assigns a task, changes an execution mode,
or alters the task ledger. Message indices always refer to the original ledger.
"""

import re
from dataclasses import dataclass

from ..context.contracts import MATCHING_EXCERPT_BYTES, decision_excerpt
from ..context.passages import narrative, passage_excerpt

_PARTS = re.compile(r"[a-z0-9][a-z0-9_./-]*|[\u3400-\u9fff]+", re.IGNORECASE)
_GAP = "\n[…省略中段…]\n".encode()
_MAX_CUES = 96
_MAX_PRIOR_EXCHANGES = 3
_MIN_FOCUSED_BYTES = 192

# The contextual candidate does not consume a historical alternative.
MAX_HISTORY_ALTERNATIVES = 3
MAX_GROUNDED_CHOICES = MAX_HISTORY_ALTERNATIVES + 1


@dataclass(frozen=True)
class OwnershipEvidence:
    messages: list[dict[str, str]]
    candidate_answer_indices: list[int]
    focused_answer_indices: list[int]


def _query_cues(text: str) -> dict[str, int]:
    if len(text) > 192:
        text = text[:160] + " " + text[-32:]
    cues = {}
    for part in _PARTS.findall(text.lower()):
        if part.isascii():
            part = part.rstrip("./-")
            if len(part) >= 3:
                cues[part] = min(len(part), 8) ** 2
        else:
            for size in (4, 3, 2):
                for offset in range(len(part) - size + 1):
                    cues[part[offset:offset + size]] = size ** 2
    return dict(sorted(cues.items(), key=lambda pair: -pair[1])[:_MAX_CUES])


def _matches(text, cues):
    lowered = text.lower()
    result = {}
    for term, weight in cues.items():
        # Lowercasing can expand a code point; offsets must address the source.
        if len(lowered) == len(text):
            first, last = lowered.find(term), lowered.rfind(term)
        else:
            first = last = -1
            for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
                last = match.start()
                if first == -1:
                    first = last
        if first >= 0:
            result[term] = (weight, first, last)
    return result


def _focused_excerpt(text, matches, limit, fallback):
    encoded = text.encode()
    if len(encoded) <= limit or limit < _MIN_FOCUSED_BYTES:
        return fallback
    shown = fallback.lower()
    # Weak, partial overlap alone cannot displace the existing context.
    missing = [(term, weight, first, last) for term, (weight, first, last) in matches.items()
               if len(term) >= 3 and term not in shown]
    if not missing:
        return fallback
    positions = [pos + len(term) // 2 for term, _, start, end in missing for pos in {start, end}]
    center = max(positions, key=lambda pos: (
        sum(weight for _, weight, start, end in missing
            if min(abs(start - pos), abs(end - pos)) <= 64),
        -pos,
    ))
    center = len(text[:center].encode())
    available = limit - 2 * len(_GAP)
    edge = available // 4
    middle = available - 2 * edge
    start = min(max(center - middle // 2, 0), len(encoded) - middle)
    intervals = sorted([(0, edge), (start, start + middle), (len(encoded) - edge, len(encoded))])
    merged = []
    for left, right in intervals:
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    # Decode each original span on its own, dropping only split code points.
    return _GAP.decode().join(encoded[left:right].decode(errors="ignore") for left, right in merged)


def project_task_ownership(messages, text: str, limit: int = MATCHING_EXCERPT_BYTES) -> OwnershipEvidence:
    """Rank on original evidence, then surface relevant spans without growing the wire budget."""
    cues = _query_cues(text)
    latest = len(messages) - 1
    ranked = []
    payload = []
    focused = []
    for i, message in enumerate(messages):
        content = message.content
        if message.role == "assistant":
            original = narrative(content)
            hits = _matches(original, cues)
            fallback = decision_excerpt(original, limit)
            excerpt = passage_excerpt(original, cues, text, limit=limit, ownership=True) if hits else fallback
            # Preserve orientation only after the main evidence has its budget.
            raw = original.encode()
            spare = limit - len(excerpt.encode()) - 2 * len(_GAP)
            if hits and len(raw) > limit and spare >= 48 and excerpt.encode() not in (raw[:limit], raw[-limit:]):
                edge = min(160, spare // 2)
                parts = [excerpt]
                if not original.startswith(excerpt):
                    parts.insert(0, raw[:edge].decode(errors="ignore"))
                if not original.endswith(excerpt):
                    parts.append(raw[-edge:].decode(errors="ignore"))
                excerpt = _GAP.decode().join(parts)
            if excerpt != fallback:
                focused.append(i)
            content = excerpt
            if 0 < i < latest and messages[i - 1].role == "user":
                question = _matches(messages[i - 1].content, cues)
                score = sum(weight for weight, _, _ in hits.values())
                score += 2 * sum(weight for weight, _, _ in question.values())
                if score:
                    ranked.append((score, i))
        payload.append({"role": message.role, "content": content})
    candidate_indices = [i for _, i in sorted(ranked, reverse=True)[:_MAX_PRIOR_EXCHANGES]]
    if latest >= 1 and (messages[latest - 1].role, messages[latest].role) == ("user", "assistant"):
        candidate_indices.append(latest)
    return OwnershipEvidence(payload, candidate_indices, focused)


def waiting_quote_matches(quote, questions):
    """Validate one visible question or exact newline-joined same-task questions."""
    return quote in questions or (
        len(questions) > 1 and quote == "\n".join(questions)
    )
