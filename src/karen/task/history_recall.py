"""Evidence selection shared by grounded ownership; never changes task state."""

from collections import Counter
from collections.abc import Mapping
from itertools import combinations

from ..intent.ownership import MAX_HISTORY_ALTERNATIVES
from .historical import short_topic_spans
from .ownership import search_for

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
    short = tuple(dict.fromkeys(term for _, term in short_topic_spans(text)))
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


def select_exchange_portfolio(primary, supplemental, query, *, required=()):
    """Choose complementary visible pairs within the existing three-pair limit.

    Both retrieval lanes have already verified original messages and channel scope.
    Preserve specific lexical coverage first, then complementary short spans;
    repeated occurrences of the same cue do not contribute extra coverage.
    The focused latest result, when supplied, remains mandatory.
    """
    search = search_for(query)
    long = dict(search.cues)
    long.update(dict.fromkeys((*search.subject, *search.target), 48))
    short = {term for _, term in short_topic_spans(query)}
    required = set(required)
    options = []
    seen = set()
    for preferred, entries in ((True, primary), (False, supplemental)):
        for entry in entries:
            idx = entry["answer_index"]
            key = (idx, entry["question"], entry["answer"])
            if key in seen or (idx in required and not preferred):
                continue
            seen.add(key)
            body = (entry["question"] + "\n" + entry["answer"]).lower()
            options.append((entry, preferred, {t for t in long if t in body},
                            {t for t in short if t in body}))
    count = min(MAX_HISTORY_ALTERNATIVES, len({o[0]["answer_index"] for o in options}))
    if count == 0:
        return []

    def rank(group):
        long_hits = set().union(*(item[2] for item in group))
        short_hits = set().union(*(item[3] for item in group))
        return (
            sum(long[t] for t in long_hits),
            len(short_hits),
            len({(frozenset(item[2]), frozenset(item[3])) for item in group}),
            len({item[0]["question"].strip() for item in group}),
            sum(item[1] for item in group),
            tuple(sorted((item[0]["answer_index"] for item in group), reverse=True)),
        )

    valid = (group for group in combinations(options, count)
             if len({o[0]["answer_index"] for o in group}) == count
             and required <= {o[0]["answer_index"] for o in group})
    best = max(valid, key=rank, default=())
    return sorted((item[0] for item in best), key=lambda e: e["answer_index"])


def merge_ownership_candidates(primary, short, query):
    """Join branches per task; maintain the ordinary three-exchange payload cap."""
    merged = {record[1]["task_id"]: record for record in primary}
    branch_terms = {term for _, term in short_topic_spans(query)}

    def visible_terms(excerpts):
        original = "\n".join(e["question"] + "\n" + e["answer"] for e in excerpts)
        return {term for term in branch_terms if term in original}

    support = {}
    for score, row, task, session, excerpts in short:
        key = row["task_id"]
        support[key] = visible_terms(excerpts)
        # Three short grams = roughly one normal three-character cue. The
        # score is only a local rank, not evidence of intent or authorization.
        score *= 4
        if key not in merged:
            merged[key] = (score, row, task, session, excerpts)
            continue
        primary_score, _, _, _, main = merged[key]
        main = select_exchange_portfolio(main, excerpts, query)
        merged[key] = (max(primary_score, score), row, task, session, main)

    # Preserve the strongest short-lane candidate if the *merged* top-k would
    # exclude it, even when that same task was also a weak lexical match.
    # Count cues on the actual merged excerpts, including primary-only tasks;
    # an unrelated task with purely redundant short overlap must not displace
    # stronger evidence. The ordinary shortlist and wire caps stay unchanged.
    if primary and support and len(merged) > MAX_HISTORY_ALTERNATIVES:
        actual = {key: visible_terms(record[-1]) for key, record in merged.items()}
        frequencies = Counter(term for terms in actual.values() for term in terms)
        supported = {key: terms & actual[key] for key, terms in support.items()}
        supported = {key: terms for key, terms in supported.items() if len(terms) >= 2}
        if supported:
            displayed = sorted(merged, key=lambda key: -merged[key][0])[:MAX_HISTORY_ALTERNATIVES]
            covered = set().union(*(actual[key] for key in displayed))
            retained = set().union(*(actual[key] for key in displayed[:-1]))
            displaced = displayed[-1]

            def weight(terms):
                return sum(1 / frequencies[term] for term in sorted(terms))

            # A lane's first result may already be visible (or may cover only
            # redundant terms). Compare *eligible* alternatives, not just that
            # first result. Preserve distinct visible coverage where the swap
            # would discard at least as much rare evidence as it contributes.
            eligible = {}
            for key, terms in supported.items():
                novel = terms - covered
                if key in displayed or not novel:
                    continue
                lost = actual[displaced] - retained - actual[key]
                if weight(novel) > weight(lost):
                    eligible[key] = novel
            if eligible:
                best = max(eligible, key=lambda key: (
                    weight(eligible[key]), weight(supported[key]), merged[key][0],
                ))
                previous, *data = merged[best]
                cutoff = merged[displaced][0]
                merged[best] = (max(previous, 1 + cutoff), *data)
    return list(merged.values())
