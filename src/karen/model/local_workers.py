"""Trusted, run-scoped deterministic workers with the original LLM as fallback.

Only an independently reviewed workflow can enroll a local implementation.
The graph, policy and output schemas remain unchanged; the engine still
validates and records the node output. Unrecognized input is never guessed.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo
import os

from dynamic_graph.models.client import ModelResponse
from dynamic_graph.graph.schemas import validate_value

from .limitation_presentation import record_internal_limitations

from ..workflow.daily_acceptance import (
    DAILY_URL, _FOOTER, _HEADING, _STATS, _public_pair,
    captured_daily_repositories, _report_rows, reviewed_daily_day,
)


@dataclass
class _Scope:
    nodes: dict
    day: str
    timezone: str
    observer: object = None
    parsed: dict | None = None


_ACTIVE = ContextVar("karen_local_worker_scope", default=None)


def parse_daily_snapshot(page, day, timezone):
    """Parse a proven daily capture; reject format changes or missing boundaries."""
    if (not isinstance(page, dict) or set(page) != {"url","title","content","truncated","extracted_bytes"}
            or page["url"] != DAILY_URL or page["truncated"] is not False
            or not isinstance(page["content"],str)
            or type(page["extracted_bytes"]) is not int
            or page["extracted_bytes"] != len(page["content"].encode())):
        raise ValueError("unverified capture")
    if date.fromisoformat(day).isoformat() != day:
        raise ValueError("invalid date")
    ZoneInfo(timezone)
    content = page["content"]
    expected = captured_daily_repositories(content)
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    body = lines[lines.index("# Trending")+2:-1]
    repos, previous, description = [], None, []
    for line in body:
        heading = _HEADING.fullmatch(line)
        stats = _STATS.fullmatch(line)
        if heading:
            if previous is not None:
                raise ValueError("unfinished repository")
            previous, description = _public_pair(heading), []
        elif stats:
            if previous is None or len(description) > 1:
                raise ValueError("ambiguous repository description")
            language, stars, forks, today = stats.groups()
            if "Built by" in language or len(language.strip())>100:
                raise ValueError("unsupported language metadata")
            repos.append({"name":previous,"url":"https://github.com/"+previous,
                          "description":description[0] if description else "",
                          "language":language.strip(),"stars":stars,"forks":forks,
                          "stars_today":today,"built_by":""})
            previous, description = None, []
        elif previous is not None and not line.startswith("#"):
            description.append(line)
        else:
            raise ValueError("unknown source row")
    if previous is not None or _report_rows(repos) != expected:
        raise ValueError("source row mismatch")
    missing_language = [r["name"] for r in repos if not r["language"]]
    missing_description = [r["name"] for r in repos if not r["description"]]
    details = [f"已按页面顺序提取全部 {len(repos)} 个仓库条目；抓取正文未截断。",
               "仓库地址由正文中的 owner/repo 标题按 GitHub 标准地址生成。",
               "来源未提供贡献者或组织名称和抓取时间。"]
    if missing_language:
        details.append("未显示语言："+ "、".join(missing_language)+"。")
    if missing_description:
        details.append("未显示描述："+ "、".join(missing_description)+"。")
    return {"source_url":DAILY_URL,"fetched_at":"","as_of_local":f"{day} ({timezone})",
            "repos":repos,"notes":"".join(details)}


@contextmanager
def reviewed_local_workers(goal, graph, observer=None):
    scope = None
    if os.getenv("KAREN_REVIEWED_LOCAL_WORKERS","on").lower() == "on":
        day = reviewed_daily_day(goal,graph)
        if day is not None:
            scope = _Scope({n.instruction:(n.id,n.output_schema.document()) for n in graph.nodes
                            if n.id in {"parse_trending","final_report"} and n.kind=="llm"},
                           day.isoformat(),goal.inputs["timezone"],observer)
            if len(scope.nodes)!=2:
                scope=None
    token = _ACTIVE.set(scope)
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def _report(data,scope):
    parsed=scope.parsed
    if parsed is None:
        raise ValueError("parser was handled by the model")
    if not isinstance(data,dict) or set(data)!={"_karen_user_timezone","date","timezone","browser_launch",
                                             "verification","source_url","fetched_at","notes"}:
        raise ValueError("report contract changed")
    if any(data[key]!=parsed[key] for key in ("source_url","fetched_at","notes")):
        raise ValueError("unproven parser result")
    verify, launch=data["verification"],data["browser_launch"]
    count=len(parsed["repos"])
    path=str(Path("/tmp").resolve()/f"github-trending-{scope.day}.html")
    if (not isinstance(verify,dict) or not isinstance(launch,dict)
            or verify.get("path")!=path or launch.get("path")!=path
            or launch.get("uri")!=Path(path).as_uri() or launch.get("launch_requested") is not True
            or type(verify.get("links_verified")) is not int or verify["links_verified"]!=count
            or type(verify.get("bytes_verified")) is not int or verify["bytes_verified"]<=0):
        raise ValueError("unproven delivery")
    limitations=["来源未返回抓取时间。","来源未提供贡献者或组织名称。"]
    for key,label in (("language","语言"),("description","描述")):
        missing=[r["name"] for r in parsed["repos"] if not r[key]]
        if missing:limitations.append("未显示"+label+"："+"、".join(missing)+"。")
    return {
        "answer":f"{scope.day} GitHub Trending HTML 已保存到 {path}，已核验 {count} 个仓库链接，并向浏览器发出打开请求。榜单来自 GitHub Trending 每日页面，为实时快照，不提供历史归档。",
        "evidence":[{"source":DAILY_URL,"text":"每日榜单来源。"},
                    {"source":"verification","text":f"文件路径：{path}；已核验仓库链接数：{count}。"},
                    {"source":"browser_launch","text":f"打开请求已发出：{launch['uri']}。"}],
        "limitations":[{"description":item} for item in limitations],
    }


def try_local_worker(request):
    scope=_ACTIVE.get()
    if (scope is None or request.role!="worker" or getattr(request,"node_attempt",1)!=1
            or request.task_instruction not in scope.nodes):
        return None
    node,expected=scope.nodes[request.task_instruction]
    if request.output_schema!=expected:
        return None
    data=request.input_data
    try:
        if (not isinstance(data,dict) or data.get("date")!=scope.day
                or data.get("timezone")!=scope.timezone
                or data.get("_karen_user_timezone")!=scope.timezone):
            return None
        if node=="parse_trending":
            if set(data)!={"_karen_user_timezone","date","timezone","page"}:
                return None
            output=parse_daily_snapshot(data["page"],scope.day,scope.timezone)
        elif node=="final_report":
            output=_report(data,scope)
        else:
            return None
        validate_value(expected,output)
    except (ValueError,TypeError,KeyError,AttributeError):
        return None
    if node=="parse_trending":
        scope.parsed=output
    elif node=="final_report":
        # Every ancillary capture detail is already in the delivered HTML
        # notes. The user-facing receipt retains snapshot date and verified
        # delivery status; do not repeat those internal capture notes.
        record_internal_limitations(output, list(range(len(output["limitations"]))))
    if scope.observer is not None:
        scope.observer.emit("worker.local_execution",data={"node":node,"provider_calls":0})
    return ModelResponse(output,usage={"input_tokens":0,"output_tokens":0,
                         "input_cache_hit_tokens":0,"input_cache_miss_tokens":0,"reasoning_tokens":0},
                         response_metadata={"local_execution":node})
