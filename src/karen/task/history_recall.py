"""Evidence selection shared by grounded ownership; never changes task state."""

import re
from collections import Counter
from collections.abc import Mapping

from ..intent.ownership import MAX_HISTORY_ALTERNATIVES

_CJK_SHORT = re.compile(r"(?=([\u3400-\u9fff]{2}))")
_MIN_ROUTING_CUE = 2
_MAX_LANE_TERMS = 32


def lookup_terms(text, cues, search, reference, *, grounded):
    """Use both lexical and short-name lanes with bounded terms per lookup."""
    if not grounded:
        return None
    lexical = dict(cues)
    if search:
        lexical.update(search.cues)
        lexical.update(dict.fromkeys((*search.subject, *search.target), 1000))
    if reference:
        lexical.update(dict.fromkeys(sorted(reference.files | reference.phrases), 1000))
        if reference.counted:
            lexical[reference.counted[0]] = 1000
    terms = tuple(term for term, _score in sorted(lexical.items(), key=lambda entry: -entry[1])
                  if len(term) >= _MIN_ROUTING_CUE)[:_MAX_LANE_TERMS]
    short = tuple(dict.fromkeys(_CJK_SHORT.findall(text))) if 4 <= len(text.strip()) <= 192 else ()
    if len(short) > _MAX_LANE_TERMS:
        # Preserve anchors from both ends of a longer question.
        half = _MAX_LANE_TERMS // 2
        short = (*short[:half], *short[-half:])
    return terms, short


def completed_evidence(session, row: Mapping):
    """For a failed task, keep only the durable prefix from its latest completed turn."""
    question, answer = row["evidence_question"], row["evidence_answer"]
    if not question or not answer:
        return None
    ends = []
    # A result can append a machine artifact manifest after the delivered answer;
    # require the exact original user input with this successful actual delivery.
    for i, message in enumerate(session.messages[1:], 1):
        previous = session.messages[i-1]
        if ((previous.role, message.role) == ("user", "assistant")
                and previous.content == question
                and (message.content == answer or message.content.startswith(answer + "\n"))):
            ends.append(i)
    if len(ends) != 1:
        return None
    return session.model_copy(update={"messages": session.messages[:ends[0]+1]})


def merge_ownership_candidates(primary, short, query):
    """Join branches per task; maintain the ordinary three-exchange payload cap."""
    merged = {record[1]["task_id"]: record for record in primary}
    primary_ids = set(merged)
    branch_terms = set(_CJK_SHORT.findall(query))
    support = {}
    for _, row, _, _, excerpts in short:
        original = "\n".join(e["question"] + "\n" + e["answer"] for e in excerpts)
        support[row["task_id"]] = {term for term in branch_terms if term in original}
    frequencies = Counter(term for terms in support.values() for term in terms)
    for score, row, task, session, excerpts in short:
        key = row["task_id"]
        # Three short grams = roughly one normal three-character cue. The
        # score is only a local rank, not evidence of intent or authorization.
        score *= 4
        if key not in merged:
            merged[key] = (score, row, task, session, excerpts)
            continue
        primary_score, _, _, _, main = merged[key]
        existing = {e["answer_index"] for e in main}
        extra = [e for e in excerpts if e["answer_index"] not in existing]
        seats = MAX_HISTORY_ALTERNATIVES - len(main)
        if extra and seats > 0:
            main = sorted([*main, *extra[-seats:]], key=lambda e: e["answer_index"])
        merged[key] = (max(primary_score, score), row, task, session, main)
    # If the strongest short-name evidence is invisible to the primary
    # matcher, preserve one place for it without growing the user/model slate.
    # Repeated generic terms in many records don't create extra support.
    if primary and support:
        best = max(support, key=lambda key: (
            sum(1 / frequencies[term] for term in sorted(support[key])),
            merged[key][0], key in primary_ids,
        ))
        if best not in primary_ids:
            scores = sorted((r[0] for r in primary), reverse=True)
            if len(scores) >= MAX_HISTORY_ALTERNATIVES:
                previous, *data = merged[best]
                merged[best] = (max(previous, 1 + scores[MAX_HISTORY_ALTERNATIVES - 1]), *data)
    return list(merged.values())
