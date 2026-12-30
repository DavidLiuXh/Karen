"""Ownerless ownership evidence and decisions, independent of admission and memory."""
import re
from dataclasses import dataclass
from typing import Literal

from ..context.passages import narrative, passage_excerpt
from ..intent.ownership import _matches
from .historical import implicit_topic_cues, short_topic_spans

_LIMIT = 640
_RELATION = re.compile(r"(?:是否|是不是|是)?属于|归入|归属|算不算|是否算|与.+?(?:有何|什么)关系")
_PREFIX = re.compile(r"^(?:我想知道|想问一下|请问|请问一下|关于|那么|那|这个|那个)[，,:：\s]*")
_CATEGORY = re.compile(r"(?:文化|遗址|类型|技术|模块|框架|系统|协议|算法|模型|方案|报告)$")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_./-]*|[\u3400-\u9fff]{3,24}")
_WORD = re.compile(r"[a-z0-9][a-z0-9_./-]*", re.I)


@dataclass(frozen=True)
class Search:
    cues: dict[str, int]
    subject: tuple[str, ...]
    target: tuple[str, ...]
    query: str = ""


def _variants(text):
    text = _PREFIX.sub("", text.strip())
    text = text.rstrip("吗么呢？?。！! ")
    if not _NAME.fullmatch(text):
        return ()
    specific = _CATEGORY.sub("", text)
    return tuple(dict.fromkeys(v.lower() for v in (text, specific) if len(v) >= 3))


def search_for(text):
    cues = implicit_topic_cues(text)
    if not 3 <= len(text.strip()) <= 1200:
        return Search({}, (), ())
    relation = _RELATION.search(text)
    subject = _variants(text[:relation.start()]) if relation else ()
    target = _variants(text[relation.end():]) if relation else ()
    return Search(cues, subject, target, text)


def _positions(text, terms):
    # Use original-string indices so UTF-8 excerpts never land in the wrong place.
    matches = []
    for term in terms:
        pattern = re.escape(term)
        if term.isascii():
            pattern = r"(?<![a-z0-9_./-])" + pattern + r"(?![a-z0-9_./-])"
        matches.extend((m.start(), m.end()) for m in re.finditer(pattern, text, re.I))
    return matches


def recall_exchanges(search, session):
    """Rank scoped original exchanges; explicit subject hits outrank broad topic overlap."""
    candidates = []
    history = session.messages
    for i in range(1, len(history)):
        q, a = history[i - 1:i + 1]
        if (q.role, a.role) != ("user", "assistant"):
            continue
        prose = narrative(a.content)
        combined = q.content + "\n" + prose
        hits = _matches(combined, search.cues)
        words = set(_WORD.findall(combined.lower()))
        terms = {s for s in hits if not s.isascii() or s in words}
        anchors = _positions(prose, search.subject)
        qa = _positions(q.content, search.subject)
        target = _positions(prose, search.target)
        near = any(abs(p[0] - t[0]) <= 145 for p in anchors for t in target)
        weight = (3 if near else 2 if anchors else 1 if qa else 0)
        if terms or weight:
            candidates.append((i, q.content, prose, terms, weight))
    if not candidates:
        return 0, []
    exhibits, covered, questions, signatures = [], set(), set(), set()
    for _ in range(min(3, len(candidates))):
        selected = max(candidates, key=lambda x: (
            x[4], sum(search.cues[t] for t in x[3] - covered), frozenset(x[3]) not in signatures,
            x[1] not in questions,
            sum(search.cues[t] for t in x[3]), x[0],
        ))
        candidates.remove(selected)
        i, q, a, terms, weight = selected
        covered.update(terms)
        questions.add(q)
        signatures.add(frozenset(terms))
        exhibits.append((weight, {
            "answer_index": i,
            "question": passage_excerpt(q, search.cues, search.query, subjects=search.subject,
                                        targets=search.target, limit=_LIMIT),
            "answer": passage_excerpt(a, search.cues, search.query, subjects=search.subject,
                                      targets=search.target, limit=_LIMIT, ownership=True),
        }))
    # Content specificity is the first sort key; lots of broad matches cannot replace it.
    score = 100000 * max(w for w, _ in exhibits) + sum(search.cues[t] for t in covered)
    return score, sorted((e for _, e in exhibits), key=lambda e: e["answer_index"])


def recall_short_exchanges(text, session):
    """Conservative fallback for two short, separate shared CJK spans.

    This is an independent candidate hint. A single shared term never
    admits a task.
    """
    spans = short_topic_spans(text)
    if not spans:
        return 0, []
    exhibits = []
    for i in range(1, len(session.messages)):
        q, a = session.messages[i-1:i+1]
        if (q.role, a.role) != ("user", "assistant"):
            continue
        prose = narrative(a.content)
        combined = q.content + "\n" + prose
        hits = [(pos, term, combined.find(term)) for pos, term in spans if term in combined]
        terms = {
            hit[1] for hit in hits if any(
                abs(hit[0] - other[0]) >= 2 and abs(hit[2] - other[2]) >= 2 and hit[1] != other[1]
                for other in hits
            )
        }
        if not terms or len(terms) < 2:
            continue
        exhibits.append((len(terms), i, q.content, prose, terms))
    selected, covered, questions, signatures = [], set(), set(), set()
    while exhibits and len(selected) < 3:
        pick = max(exhibits, key=lambda e: (
            len(e[4] - covered), frozenset(e[4]) not in signatures,
            e[2] not in questions, e[0], e[1],
        ))
        exhibits.remove(pick)
        selected.append(pick)
        covered.update(pick[4])
        questions.add(pick[2])
        signatures.add(frozenset(pick[4]))
    exhibits = selected
    excerpts = []
    for _, i, q, prose, terms in sorted(exhibits, key=lambda e: e[1]):
        cues = dict.fromkeys(sorted(terms), 4)
        excerpts.append({"answer_index": i,
            "question": passage_excerpt(q, cues, text, limit=_LIMIT),
            "answer": passage_excerpt(prose, cues, text, limit=_LIMIT, ownership=True),
        })
    return max((score for score, *_ in exhibits), default=0), excerpts


@dataclass(frozen=True)
class Ownership:
    outcome: Literal["attach", "clarify", "independent"]
    reason: str
    slot: int | None = None
    answer_indices: tuple[int, ...] = ()


def adjudicate(decision, visible, hidden_score=None):
    if decision.history_ambiguous:
        return Ownership("clarify" if len(visible) > 1 else "independent", "ambiguous")
    owner = decision.history_owner
    if owner is None:
        return Ownership("independent", "not_supported")
    if not 1 <= owner <= len(visible):
        return Ownership("independent", "unknown_candidate")
    score, anchors = visible[owner - 1]
    indices = tuple(sorted(decision.history_answer_indices))
    if not indices or not set(indices) <= anchors:
        return Ownership("independent", "invalid_evidence")
    if hidden_score is not None and hidden_score >= score:
        return Ownership("clarify", "unshown_competitor")
    if decision.schedule_reminder or decision.capability_question or decision.weixin_message:
        return Ownership("independent", "separate_action")
    if decision.history_basis == "result":
        if (decision.input_types != ["task_request"] or decision.handling != "assess"
                or decision.conversation_answer):
            return Ownership("clarify", "result_requires_action_assessment")
        return Ownership("attach", "result_confirmed", owner - 1, indices)
    if decision.history_basis == "scope":
        read_only_question = decision.input_types == ["question"] and (
            (decision.handling == "respond" and decision.conversation_answer)
            or (decision.handling == "assess" and not decision.conversation_answer)
        )
        if not read_only_question:
            return Ownership("independent", "scope_requires_conceptual_question")
        return Ownership("attach", "scope_confirmed", owner - 1, indices)
    return Ownership("attach", "evidence_confirmed", owner - 1, indices)
