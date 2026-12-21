"""Project ownership evidence from original prose, apart from delivery metadata."""

import json
import re

# Question dimensions, not named entities or subject-domain keywords.
_FACETS = tuple((re.compile(q, re.I), re.compile(a, re.I)) for q, a in (
    (r"哪几类|几种|分类|分期|分(?:为|成)|哪些.{0,6}(?:类型|阶段)|kinds|types|classif|categor",
     r"分为|分成|类型|阶段|类别|区域|分区|一类|另一类|其一|其二|一是|二是|categorized|classified|types?|variants?|first|second"),
    (r"为何|为什么|原因|原理|机制|why|mechanism",
     r"因为|由于|因此|导致|所以|机制|原因|because|therefore|causes?|results?"),
    (r"有哪些区别|区别|差异|对比|相比|比较|difference|versus|compare",
     r"区别|差异|不同|前者|后者|相比|而|分别|whereas|unlike|contrast|both"),
    (r"怎么|如何|步骤|流程|how (?:to|do|does)|procedure",
     r"先|之后|然后|步骤|再|最后|首先|其次|first|next|then|step"),
    (r"代表|典型|特征|特点|characterist|typical|representative",
     r"典型|代表|常见|特点|特征|主要|例如|typical|representative|usually|for example"),
))
_BOUNDARY = re.compile(r"\n+|(?<=[。！？!?])|(?<=[.])(?=\s)")
_GAP = "\n[…]\n"


def _inside_fence(text):
    fence = None
    for m in re.finditer(r"(?m)^ {0,3}(`{3,}|~{3,})([^\n]*)$", text):
        mark, info = m.groups()
        if fence is None:
            fence = mark
        elif mark[0] == fence[0] and len(mark) >= len(fence) and not info.strip():
            fence = None
    return fence is not None


def narrative(text):
    """Remove only Karen's machine-shaped appended artifact manifest from an answer.

    The saved answer, normal rendered content and exact-file routing stay intact.
    Do not strip code, user prose, or arbitrary JSON.
    """
    while "\n" in text:
        body, _, tail = text.rpartition("\n")
        if not body.strip() or not tail.lstrip().startswith('{"artifacts"') or len(tail) > 65536:
            break
        try:
            value = json.loads(tail)
        except (ValueError, RecursionError):
            break
        items = value.get("artifacts") if isinstance(value, dict) and set(value) == {"artifacts"} else None
        if not isinstance(items, list) or not items or not all(
            isinstance(item, dict) and isinstance(item.get("path"), str)
            and isinstance(item.get("node_id"), str) and type(item.get("attempt")) is int
            and item.get("commit_state") in ("committed", "staged", "discarded")
            for item in items
        ):
            break
        if _inside_fence(body):
            break
        text = body.rstrip()
    return text


def _clip(text, cap, anchor=0):
    raw = text.encode("utf-8")
    if len(raw) <= cap:
        return text
    middle = len(text[:anchor].encode("utf-8"))
    budget = max(0, cap - 6)
    start = min(max(0, middle - budget // 3), max(0, len(raw) - budget))
    end = start + budget
    return ("…" if start else "") + raw[start:end].decode("utf-8", "ignore") + ("…" if end < len(raw) else "")


def passage_excerpt(text, cues, query="", *, subjects=(), targets=(), limit=640, ownership=False):
    """Choose original coherent spans that retain both the topic and the asked dimension."""
    if len(text.encode()) <= limit:
        return text
    dimensions = [answer for question, answer in _FACETS if question.search(query)]
    cues = {**cues, **dict.fromkeys(subjects, 48), **dict.fromkeys(targets, 24)}
    # Offset quote boundaries are based on the original text, not its normalized form.
    cuts = [0, *(m.end() for m in _BOUNDARY.finditer(text)), len(text)]
    cuts = sorted(set(cuts))
    choices = []
    for i, j in enumerate(cuts[:-1]):
        for k in range(i + 1, min(i + 5, len(cuts))):
            end = cuts[k]
            part = text[j:end].strip()
            if not part:
                continue
            if re.search(r"\n[ \t]*\n", part):
                break  # Never collect padding from another paragraph.
            lower = part.lower()
            terms = {term for term in cues if term in lower}
            if not terms:
                continue
            if len(part.encode()) > limit:
                if k > i + 1:
                    break
                # For a very long unit still search at its actual topic anchors.
                windows = {_clip(part, limit, match)
                           for term in terms for match in (lower.find(term), lower.rfind(term))}
            else:
                windows = {part}
            for excerpt in sorted(windows):
                lower = excerpt.lower()
                matched = {term for term in terms if term in lower}
                if not matched:
                    continue
                facet = {m[0].lower() for pattern in dimensions for m in pattern.finditer(excerpt)}
                explicit = sum(term in matched for term in subjects)
                both = bool(explicit or not subjects) and bool(facet)
                weight = sum(cues[t] for t in matched)
                # Prefer dense evidence over repeats and avoid generic prose when a
                # passage covers both the object and the requested dimension.
                size = len(excerpt.encode())
                # An immediately adjacent sentence in the same paragraph may
                # name examples without repeating the full retrieval term.
                # For ownership, preserve substantive treatment of the same object, not
                # incidental coverage of more generic words from the new request.
                # This only ranks original excerpts; it never supplies a decision.
                anchor_terms = [term for term in matched if len(term) >= 3] if ownership else []
                widest = max((len(term) for term in anchor_terms), default=0)
                repeated = max((len(term) * min(2, lower.count(term) - 1)
                                for term in anchor_terms), default=0)
                score = (explicit, both, min(len(facet), 8),
                         repeated, widest,
                         weight, min(size, 360), -size, -j)
                choices.append((score, j, end, excerpt, matched, facet))
    if not choices:
        return _clip(text, limit)
    first = max(choices, key=lambda x: x[0])
    _, begin, end, excerpt, matched, facet = first
    remaining = limit - len(excerpt.encode()) - len(_GAP.encode())
    others = [x for x in choices if (x[2] <= begin or end <= x[1])
              and len(x[3].encode()) <= remaining and (x[4] - matched or x[5] - facet)]
    if not others:
        return excerpt
    second = max(others, key=lambda x: (len(x[4] - matched), len(x[5] - facet), x[0]))
    return _GAP.join(x[3] for x in sorted((first, second), key=lambda x: x[1]))
