"""High-confidence distinction between ledger enumeration and subject recall.

Unrecognized wording stays with semantic analysis. The ledger has no topic
filter, so a specific subject must never be turned into an unfiltered list.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from unicodedata import normalize

# Match the complete read-only request after removing a recognized date
# phrase. This deliberately excludes compound commands and topic modifiers.
_ZH_INTERACTION = re.compile(
    r"(?:(?:请|能否|可以)?(?:帮我|给我)?(?:列出|列一下|统计|数一下|回顾))?"
    r"(?:(?:我|我们|你|咱们)(?:一共|总共|都|总计|还)?(?:向你|问你|给你|和你|跟你|一起)?"
    r"(?:问|聊|谈|讨论|交流|说|提)(?:过|了)?(?:你|我)?(?:的|都)?(?:哪些|什么|几个|多少)?"
    r"(?:个)?(?:问题|话题|主题|对话|交流|问答|内容|记录)?"
    r"|(?:我|我们)?(?:的)?(?:全部|所有)?(?:问题|对话|交流|问答|聊天记录|提问记录))"
)
_ZH_TASK = re.compile(
    r"(?:(?:请|能否|可以)?(?:帮我|给我)?(?:列出|列一下|统计|数一下|回顾))?"
    r"(?:我|我们|你)?(?:一共|总共|都|总计)?"
    r"(?:(?:交给你|提交|执行|处理|安排)(?:过|了|的)?)?"
    r"(?:全部|所有)?(?:(?P<status>完成|成功|失败|取消)(?:过|了|的)?)?"
    r"(?:哪些|什么|几个|多少|所有|全部)?(?:个)?(?:任务|执行任务)"
)
_EN_INTERACTION = re.compile(
    r"(?:please )?(?:(?:list|show|count) (?:me |all |the |my |our |of )*(?:questions|chats|conversations|interactions)"
    r"(?: (?:i asked(?: you)?|we had|we discussed))?"
    r"|(?:what|which|how many) (?:questions|chats|conversations|interactions) (?:did i ask(?: you)?|did we have)"
    r"|what did we (?:discuss|talk about))"
)
_EN_TASK = re.compile(
    r"(?:please )?(?:(?:list|show|count) (?:me |all |the |my |our |of )*"
    r"(?:(?P<status>completed|successful|failed|cancell?ed) )?tasks(?: (?:i submitted|we ran))?"
    r"|(?:what|which|how many) tasks (?:did i submit|did we run|did you complete))"
)
_DATE_QUALIFIER = re.compile(
    r"今天|昨天|前天|今早|昨晚|"
    r"(?:(?:\d{4}年)?\d{1,2}月)?\d{1,2}日(?:至|到|—|-)(?:(?:\d{4}年)?\d{1,2}月)?\d{1,2}日|"
    r"(?:\d{4}年)?\d{1,2}月\d{1,2}日|"
    r"\b(?:yesterday|today|the day before yesterday)\b", re.IGNORECASE,
)
_ZH_NAMED_TOPIC = re.compile(
    r"(?:聊|谈|讨论|交流|问|提)(?:过|了)(?:关于|围绕|针对)(?P<named>[^，,。;；?!？！]{1,45})的(?:哪些|什么)"
)
_ZH_TOPIC = re.compile(
    r"(?:我们|咱们|我|你).{0,36}?(?:聊|谈|讨论|交流|问|提).{0,40}?(?:过|了)"
    r".{0,12}?(?:哪些|什么)(?P<subject>[^。;；?!？！]{1,65})"
    r"|(?:关于|围绕|针对|就)(?P<modifier>[^，,。;；?!？！]{1,55})"
    r"[^;；?!？！]{0,25}(?:聊|谈|讨论|交流|问|提)(?:过|了)?(?:哪些|什么|的)",
)
_EN_TOPIC = re.compile(
    r"\b(?:discussed|talked|asked|did (?:we|i) (?:discuss|talk|ask))\b.{0,35}"
    r"\b(?:about|concerning|regarding) (?P<subject>[^?!.;]{1,80})",
)
_OUTSIDE_TOPIC = re.compile(r"(?:帮我|请你|下载|发送|打开|重跑|再查|并且|同时|然后|并(?:发|做|执行|下载)|\b(?:send|download|rerun|execute|and then)\b)")
_GENERIC_SUBJECTS = {
    "问题", "话题", "主题", "对话", "交流", "问答", "内容", "记录", "事", "方面", "事情", "的", "时候",
    "questions", "chats", "conversations", "interactions", "things", "topics", "issues",
}
_STATUS = {"完成":"COMPLETED", "成功":"COMPLETED", "失败":"FAILED", "取消":"CANCELLED",
           "completed":"COMPLETED", "successful":"COMPLETED", "failed":"FAILED",
           "canceled":"CANCELLED", "cancelled":"CANCELLED"}


@dataclass(frozen=True)
class RecallScope:
    kind: str
    target: str | None = None
    status: str | None = None


def recall_scope(text: str, *, calendar_span: str | None = None) -> RecallScope | None:
    normalized = normalize("NFKC", text).casefold().strip()
    # Only remove temporal qualifiers at boundaries of the recognition
    # problem; dates do not establish whether a query is about the ledger.
    clean = normalized.replace(normalize("NFKC", calendar_span).casefold(), " ", 1) if calendar_span else normalized
    if not calendar_span:
        clean = _DATE_QUALIFIER.sub(" ", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" ?!.。，,？!！")
    zh = re.sub(r"[ ,，]", "", clean).removesuffix("吗")
    requested = bool(re.search(r"列|统计|回顾|多少|几个|哪些|什么", clean) or "?" in normalized)
    if (requested and _ZH_INTERACTION.fullmatch(zh)) or _EN_INTERACTION.fullmatch(clean):
        return RecallScope("collection", "interactions")
    match = _ZH_TASK.fullmatch(zh) or _EN_TASK.fullmatch(clean)
    # A noun by itself ('任务') is not a request to list the ledger.
    if match and (re.search(r"列|统计|多少|几个|哪些|全部|所有|list|show|count|what|which|how many", clean)
                  or calendar_span):
        return RecallScope("collection", "tasks", _STATUS.get(match.group("status") or ""))
    if not _OUTSIDE_TOPIC.search(clean):
        topic = _ZH_NAMED_TOPIC.search(clean) or _ZH_TOPIC.search(clean) or _EN_TOPIC.search(clean)
        if topic:
            subject = next((value for value in topic.groupdict().values() if value), "")
            subject = subject.strip(" ?!.。，,？!！").removeprefix("的")
            if subject and subject not in _GENERIC_SUBJECTS:
                return RecallScope("detail")
    return None
