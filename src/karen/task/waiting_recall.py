"""Select pending questions before applying the existing routing wire budget."""

import re
from collections import Counter

from ..context.contracts import decision_excerpt
from ..context.passages import passage_excerpt
from .historical import short_topic_spans
from .ownership import search_for

MAX_WAITING_TASKS = 8
MAX_WAITING_QUESTIONS = 2
MAX_WAITING_EXCERPT = 256


def select_waiting(text, snapshots):
    """Rank only scoped durable snapshots; scores are hints, never assignment."""
    search = search_for(text)
    long = dict(search.cues)
    long.update(dict.fromkeys((*search.subject, *search.target), 48))
    short = {cue for _, cue in short_topic_spans(text)}
    cues = {**dict.fromkeys(short, 4), **long}

    patterns = {
        cue: re.compile(r"(?<![a-z0-9_./-])" + re.escape(cue) + r"(?![a-z0-9_./-])", re.I)
        for cue in cues if cue.isascii()
    }

    def terms(content):
        body = content.lower()
        return {cue for cue in cues if (patterns[cue].search(body) if cue in patterns else cue in body)}

    evidence = []
    for order, snapshot in enumerate(snapshots):
        task, session, _ = snapshot
        question_hits = [terms(q) for q in session.questions]
        support = terms(task.title) | set().union(*question_hits)
        evidence.append((order, snapshot, support, question_hits))
    frequencies = Counter(cue for _, _, hits, _ in evidence for cue in hits)

    def score(hits):
        return sum(cues[cue] / frequencies[cue] for cue in sorted(hits))

    # Preserve visible order for ordinary small lists; only truncate after
    # comparing every pending task's title and every pending question.
    if len(evidence) > MAX_WAITING_TASKS:
        evidence = sorted(evidence, key=lambda item: (score(item[2]), item[0]), reverse=True)[:MAX_WAITING_TASKS]
    summaries, selected = [], []
    for _, snapshot, _, question_hits in evidence:
        task, session, _ = snapshot
        questions = list(session.questions)
        remaining = list(range(len(questions)))
        indices, covered, signatures = [], set(), set()
        if len(remaining) <= MAX_WAITING_QUESTIONS:
            indices = remaining
        else:
            while remaining and len(indices) < MAX_WAITING_QUESTIONS:
                pick = max(remaining, key=lambda i: (
                    score(question_hits[i] - covered), frozenset(question_hits[i]) not in signatures,
                    score(question_hits[i]), -i,
                ))
                indices.append(pick)
                remaining.remove(pick)
                covered.update(question_hits[pick])
                signatures.add(frozenset(question_hits[pick]))
            indices.sort()
        summaries.append({
            "title": (passage_excerpt(task.title, cues, text, limit=MAX_WAITING_EXCERPT)
                      if terms(task.title) else decision_excerpt(task.title, MAX_WAITING_EXCERPT)),
            "questions": [
                passage_excerpt(questions[i], cues, text, limit=MAX_WAITING_EXCERPT)
                if question_hits[i] else decision_excerpt(questions[i], MAX_WAITING_EXCERPT)
                for i in indices
            ],
        })
        selected.append(snapshot)
    return summaries, selected
