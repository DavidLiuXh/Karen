"""Conservative local selectors for finding a task from an explicit history reference."""

import re
from dataclasses import dataclass
from unicodedata import normalize

from ..context.passages import narrative, passage_excerpt
from ..intent.ownership import _matches, _query_cues

_FILES = re.compile(
    r"(?<![a-z0-9_.-])([a-z0-9_][a-z0-9_.-]{0,90}\."
    r"(?:md|txt|pdf|html?|json|csv|tsv|xlsx?|docx|pptx|py|js|ya?ml|png|jpe?g|svg))"
    r"(?![a-z0-9_.-])"
)
_BACK = re.compile(r"上次|上一(?:次|轮|份|版)|前面|此前|之前|先前|刚(?:才|刚)|"
                   r"那(?:些|几|一?份|一?篇|个|\s*\d)|继续|接着|"
                   r"\b(?:previous(?:ly)?|earlier|last time|that (?:file|report|list)|resume)\b")
_FILE_ACTION = re.compile(r"打开|保存|修改|编辑|更新|验证|核对|读取|下载|"
                          r"\b(?:open|edit|update|read|verify|download)\b")
_COUNTED = re.compile(r"([\u3400-\u9fff]{2,12})那\s*(\d{1,3})\s*([篇份本项条])")
_QUOTES = re.compile(r"《([^》]{4,70})》|[「“]([^」”]{4,70})[」”]|\"([^\"\n]{4,70})\"")
_KIND = {
    "papers": re.compile(r"论文|学术|\b(?:papers?|articles?)\b"),
    "reports": re.compile(r"报告|清单|\b(?:reports?|lists?)\b"),
}


def _normal(value):
    return normalize("NFKC", value).casefold()


@dataclass(frozen=True)
class HistoryReference:
    files: frozenset[str]
    phrases: frozenset[str]
    counted: tuple[str, str, str] | None
    kind: str | None
    explicit_past: bool

    @property
    def strong(self):
        return bool(self.files or self.phrases or self.counted)

    def matches(self, text, title):
        """True only for a concrete reference, never topical overlap alone."""
        value = _normal(text)
        if self.files and not self.files <= set(_FILES.findall(value)):
            return False
        if self.phrases and not all(phrase in value for phrase in self.phrases):
            return False
        if self.counted:
            topic, count, unit = self.counted
            if topic not in value and topic not in _normal(title):
                return False
            if not re.search(rf"(?<!\d){re.escape(count)}\s*{unit}", value):
                return False
        return self.strong

    def near(self, text):
        return self.kind is not None and bool(_KIND[self.kind].search(_normal(text)))


def history_reference(text):
    """Non-referential direct questions do not open the task store for search."""
    if len(text) > 1200:
        return None
    query = _normal(text)
    files = frozenset(_FILES.findall(query))
    back = _BACK.search(query)
    if not back and not (files and _FILE_ACTION.search(query)):
        return None
    counted = _COUNTED.search(query)
    phrases = frozenset(next(part for part in match if part) for match in _QUOTES.findall(query))
    if len(files) + len(phrases) > 3:
        return None
    kind = next((name for name, pattern in _KIND.items() if pattern.search(query)), None)
    if not kind and re.search(r"下载(?:那|这)(?:[几数多]|\d+)[篇份]", query):
        kind = "papers"
    if not (files or phrases or counted) and (
        kind is None or re.search(r"那|上次|之前|前面|此前|上一|刚才|\bprevious|earlier", query) is None
    ):
        return None
    collection = None
    if counted:
        topic, count, unit = counted.groups()
        topic = re.sub(r"^(?:(?:之前|此前|先前|上次|前面|核对|查看|帮我)(?:的)?)+", "", topic)
        if len(topic) >= 2:
            collection = (topic, count, unit)
    return HistoryReference(files, phrases, collection, kind, bool(back))


def matching_answers(reference, session, title):
    found = []
    history = session.messages
    for i in range(1, len(history)):
        question, answer = history[i - 1:i + 1]
        if (question.role, answer.role) != ("user", "assistant"):
            continue
        quote = question.content + "\n" + answer.content
        if reference.matches(quote, title):
            found.append(i)
    return tuple(found)


# These phrases describe the request, not the object it might refer to.
_RELATION_CUES = re.compile(r"关系|关联|区别|联系|对比|比较|差异|有什么不同|是否相同|怎么衔接|"
                            r"\b(?:compare|versus|vs|difference|relationship|related)\b", re.I)
_QUERY_FRAME = re.compile(r"请问|请帮我|请给出|帮我|能不能|可不可以|详细|怎么理解|"
                          r"是什么意思|为什么|是什么|怎么样|有哪些|如何|是否|有没有|"
                          r"能否|有什么|之间|有关|这一轮|上次提到的|前面提到的|之前提到的")
# Discussion-history wording describes the source and breadth, not the subject.
# Remove whole phrases before forming CJK n-grams (not just individual words).
_DISCUSSION_FRAME = re.compile(
    r"(?:(?:我们|你我|咱们)(?:以前|之前|过去|先前|曾经)?(?:讨论|聊|谈|说|提到|探讨|交流)(?:过|了)?"
    r"|(?:哪些|什么)(?:方面|内容|话题|主题|问题)(?:的问题)?"
    r"|\b(?:we (?:have )?(?:discussed|covered|talked about)|"
    r"what (?:topics|aspects|questions)(?: did we (?:discuss|cover|talk about))?)\b)",
    re.I,
)
# Expand a shared subject in coordinated labels, e.g. “X一期与二期”.
# This is a search hint only and is never presented to the model as a fact.
_ORDINAL = r"[零〇一二三四五六七八九十百0-9]{1,4}(?:期|号|版|段|类|层|代|型|组|款)"
_COORDINATED_LABEL = re.compile(
    r"([\u3400-\u9fff]{2,12}?)(" + _ORDINAL + r")\s*(?:与|和|及|跟|、|/|对比|相比)\s*("
    + _ORDINAL + r")"
)
_WORDS = re.compile(r"[a-z0-9][a-z0-9_./-]*", re.I)
_COMMON_WORDS = frozenset(
    "what when where which does would could should please explain the and with from this that "
    "about into have has can are was were how why tell help".split()
)
_IMPLICIT_EXCHANGES = 3
_HISTORY_EXCERPT_BYTES = 640


_SHORT_QUESTION_FRAME = re.compile(r"当前|目前|现在")
_SHORT_CJK = re.compile(r"(?=([\u3400-\u9fff]{2}))")


def short_topic_spans(text):
    """Return short object cues, not question scaffolding or joined fragments."""
    if not 4 <= len(text.strip()) <= 192:
        return ()
    def blank(match):
        return " " * len(match[0])

    content = _SHORT_QUESTION_FRAME.sub(blank, _QUERY_FRAME.sub(blank, text))
    return tuple((m.start(), m[1]) for m in _SHORT_CJK.finditer(content))


def implicit_topic_cues(text):
    """Inexpensive retrieval only; lexical overlap never decides ownership."""
    if not 3 <= len(text.strip()) <= 1200:
        return {}
    raw_topic = _DISCUSSION_FRAME.sub(" ", _normal(text))
    topic = _RELATION_CUES.sub(" ", _QUERY_FRAME.sub(" ", raw_topic))
    min_cjk = 3 if _RELATION_CUES.search(text) or _BACK.search(text) else 4
    cues = {term: score for term, score in _query_cues(topic).items()
            if (term.isascii() and not term.isdigit() and term not in _COMMON_WORDS)
            or (not term.isascii() and len(term) >= min_cjk)}
    for match in list(_COORDINATED_LABEL.finditer(topic))[:4]:
        subject, first, second = match.groups()
        # A sentence prefix can be part of the run; preserve a few suffixes so
        # the actual named subject can match the original history.
        for size in range(2, min(len(subject), 8) + 1):
            for ordinal in (first, second):
                term = subject[-size:] + ordinal
                cues[term] = min(len(term), 8) ** 2
    return cues


def implicit_task_evidence(cues, session, *, query=""):
    """Rank recent original exchanges by coverage; preserve separate supporting turns."""
    ranked = []
    history = session.messages
    for i in range(1, len(history)):
        question, answer = history[i - 1:i + 1]
        if (question.role, answer.role) != ("user", "assistant"):
            continue
        prose = narrative(answer.content)
        combined = question.content + "\n" + prose
        hits = _matches(combined, cues)
        words = set(_WORDS.findall(combined.lower()))
        terms = {term for term in hits if not term.isascii() or term in words}
        if terms:
            ranked.append((i, question.content, prose, terms))
    if not ranked:
        return 0, []
    exhibits, covered, questions, signatures = [], set(), set(), set()
    while ranked and len(exhibits) < _IMPLICIT_EXCHANGES:
        pick = max(ranked, key=lambda row: (
            sum(cues[t] for t in row[3] - covered), frozenset(row[3]) not in signatures,
            row[1] not in questions,
            sum(cues[t] for t in row[3]), row[0],
        ))
        ranked.remove(pick)
        i, question, answer, terms = pick
        covered.update(terms)
        questions.add(question)
        signatures.add(frozenset(terms))
        exhibits.append({
            "answer_index": i,
            "question": passage_excerpt(question, cues, query, limit=_HISTORY_EXCERPT_BYTES),
            "answer": passage_excerpt(answer, cues, query, limit=_HISTORY_EXCERPT_BYTES, ownership=True),
        })
    return sum(cues[term] for term in covered), sorted(exhibits, key=lambda row: row["answer_index"])
