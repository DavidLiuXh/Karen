"""Machine acceptance for the reviewed daily report; unobserved properties stay unknown."""

import json
import os
import re
import stat
from dataclasses import dataclass
from datetime import date, datetime
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..prompt.prompts import NATURAL_PROSE_INSTRUCTION
from ..tools.trending import github_trending_renderer
from .contracts import CriterionEvidence
from .daily_proof import DAILY_URL, _open_fd

_REVIEWED_GRAPH = "7dcf486ad0fc686596cbd1c80946d011aa6bc8f4615f848ec8ec5593fb973922"
# The acceptance checks cover receipt and source contracts, not prose style.
_REVIEWED_EXECUTION_GRAPH = "04d3d9691970c5b74948f8ee3224e70ffac6a0854c4880831f36dcd05b5fbcd0"
_REVIEWED_OBJECTIVE = "7f2025c9d64dbece5e887c48aaa2404fc7bfc5b2c1c5beb4b6c47f4fea5acc6e"
_REVIEWED_RENDER = "1213306b4e70752e4239887437c5d8e1ee4574dfb803b252e07a0633f3eef158"
_SOURCE = "fetch_trending"
_SOURCE_CAP = "deepseek.fetch@1.0.0"
_FOOTER = "You can’t perform that action at this time."
_NAME = r"[A-Za-z0-9_.-]{1,100}"
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{1,10})"
_HEADING = re.compile(rf"##\s+({_NAME})\s*/\s*({_NAME})")
_REPO_NAME = re.compile(rf"({_NAME})\s*/\s*({_NAME})")
_STATS = re.compile(rf"(.*?)\s*({_NUMBER})\s+({_NUMBER})\s+Built by\s+({_NUMBER})\s+stars? today")
_COUNT = re.compile(rf"\+?({_NUMBER})")
_TODAY = re.compile(rf"\+?({_NUMBER})(?:\s+stars? today)?")
_CRITERIA = {
    "criterion_2": "页面布局美观、排版清晰，适合直接浏览阅读。",
    "criterion_3": "页面为可正常打开和渲染的完整 HTML 文档。",
    "nonempty_trending": "依据 DeepSeek 抓取正文至少提取一个带链接的真实榜单仓库。",
    "browser_launch": "完成写入和回读后发出本地浏览器打开该文件的请求。",
}


@dataclass(frozen=True)
class DailyReviewPlan:
    route: str
    checks: tuple[CriterionEvidence, ...]
    pending_ids: tuple[str, ...]
    source_summary: dict


def _public_pair(match):
    owner, repo = match.groups()
    if owner in {".", ".."} or repo in {".", ".."}:
        raise ValueError("invalid repository name")
    return f"{owner}/{repo}"


def _count(value, *, today=False):
    match = (_TODAY if today else _COUNT).fullmatch(value.strip())
    if not match:
        raise ValueError("unrecognized repository counter")
    return int(match[1].replace(",", ""))


def captured_daily_repositories(content):
    """Strictly parse only a bounded, explicitly delimited daily capture."""
    if not isinstance(content, str) or len(content.encode()) > 8192:
        raise ValueError("source size or shape is unsupported")
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if lines.count("# Trending") != 1 or not lines or lines[-1] != _FOOTER:
        raise ValueError("source lacks the expected boundaries")
    body = lines[lines.index("# Trending") + 1:-1]
    if not body or body[0] != "See what the GitHub community is most excited about today.":
        raise ValueError("source daily heading is missing")
    rows = []
    previous = None
    seen = set()
    for line in body[1:]:
        if line.startswith("#"):
            match = _HEADING.fullmatch(line)
            if not match or previous is not None:
                raise ValueError("source contains an incomplete or unfamiliar row")
            previous = _public_pair(match)
        elif match := _STATS.fullmatch(line):
            if previous is None or previous.lower() in seen:
                raise ValueError("source contains detached or duplicate counters")
            language, stars, forks, today = match.groups()
            rows.append((previous, language.strip(), _count(stars), _count(forks), _count(today)))
            seen.add(previous.lower())
            previous = None
        elif previous is None:
            raise ValueError("source contains unrecognized text outside a repository")
    if previous is not None or not 1 <= len(rows) <= 32:
        raise ValueError("source capture is empty, incomplete or out of bounds")
    return rows


def _report_rows(parsed):
    rows = []
    for repo in parsed:
        match = _REPO_NAME.fullmatch(repo["name"].strip())
        if not match:
            raise ValueError("unrecognized repository name")
        name = _public_pair(match)
        if repo["url"] != "https://github.com/" + name:
            raise ValueError("unexpected repository URL")
        rows.append((
            name, repo["language"].strip(), _count(repo["stars"]), _count(repo["forks"]),
            _count(repo["stars_today"], today=True),
        ))
    return rows


def reviewed_daily_day(goal, graph):
    """Return the day only for the reviewed topology, renderer and exact criteria."""
    try:
        if (
            set(goal.inputs) != {"timezone", "workflow_parameters"}
            or set(goal.inputs["workflow_parameters"]) != {"date"}
            or set(goal.context) - {"reference_time_utc", "timezone", "workflow"}
            or goal.parent_run_id
        ):
            return None
        day = date.fromisoformat(goal.inputs["workflow_parameters"]["date"])
        if goal.inputs["workflow_parameters"]["date"] != day.isoformat():
            return None
        ZoneInfo(goal.inputs["timezone"])
        normalized_objective = goal.objective.replace(day.isoformat(), "<DAY>")
        if sha256(normalized_objective.encode()).hexdigest() != _REVIEWED_OBJECTIVE:
            return None
        expected = {
            **_CRITERIA,
            "criterion_1": f"HTML 页面包含 {day.isoformat()} 当天获取的 GitHub Trending 仓库信息。",
        }
        if len(goal.success_criteria) != len(expected) or {
            c.id: c.description for c in goal.success_criteria
        } != expected:
            return None
        doc = graph.document()
        writer, = [node for node in doc["nodes"] if node["id"] == "write_html"]
        bindings = writer["input_bindings"]
        target = str(Path("/tmp").resolve() / f"github-trending-{day.isoformat()}.html")
        if bindings.get("path") != {"literal": target} or type(bindings.get("overwrite", {}).get("literal")) is not bool:
            return None
        bindings["path"] = {"literal": "<DAILY_DEST>"}
        bindings["overwrite"] = {"literal": False}
        if _graph_fingerprint(doc) == _REVIEWED_GRAPH:
            return day
        return day if _daily_execution_fingerprint(doc) == _REVIEWED_EXECUTION_GRAPH else None
    except (AttributeError, KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        return None


def _graph_fingerprint(document):
    encoded = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def _daily_execution_fingerprint(document):
    """Ignore only the exact shared prose suffix on both registered model nodes."""
    relevant = {"parse_trending", "final_report"}
    nodes = []
    for node in document["nodes"]:
        if node["id"] in relevant:
            instruction = node.get("instruction")
            if not isinstance(instruction, str) or not instruction.endswith(NATURAL_PROSE_INSTRUCTION):
                return None
            node = {**node, "instruction": instruction.removesuffix(NATURAL_PROSE_INSTRUCTION)}
            relevant.remove(node["id"])
        nodes.append(node)
    return None if relevant else _graph_fingerprint({**document, "nodes": nodes})


async def reviewed_daily_renderer():
    """Changes that alter the versioned probe fall back to the ordinary review."""
    fixture = {"date": "2000-01-01", "timezone": "UTC", "trending_data": {
        "source_url": DAILY_URL, "fetched_at": "", "as_of_local": "2000-01-01 (UTC)", "notes": "fixture",
        "repos": [{"name": "fixture/repo", "url": "https://github.com/fixture/repo",
                   "description": "test <not a tag>", "language": "Python", "stars": "10", "forks": "2",
                   "stars_today": "1", "built_by": ""}],
    }}
    rendered = await github_trending_renderer().handler(fixture, None)
    return sha256(rendered["html"].encode()).hexdigest() == _REVIEWED_RENDER


def fetch_commit_timestamp(directory, result):
    """Read the committed fetch clock, bound to the same returned artifact and run."""
    try:
        artifact, = [a for a in result.artifacts if a.get("node_id") == _SOURCE and a.get("commit_state") == "committed"]
        ref = artifact.get("path") or artifact.get("ref")
        if not isinstance(ref, str):
            return None
        path = Path(ref)
        if path.is_absolute():
            path = path.relative_to(directory)
        attempt = artifact.get("attempt")
        if type(attempt) is not int or attempt < 1 or path.as_posix() != f"artifacts/{_SOURCE}-{attempt}.json":
            return None
        with _open_fd(directory, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY) as parent:
            with _open_fd("events.jsonl", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent) as fd:
                info = os.fstat(fd)
                if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 262144:
                    return None
                # Duplicate the fd so the context manager remains the sole owner.
                with os.fdopen(os.dup(fd), "rb") as handle:
                    raw = handle.read(262145)
                if len(raw) > 262144:
                    return None
        events = [json.loads(line) for line in raw.splitlines()]
        rows = [e for e in events if e.get("node_id") == _SOURCE and e.get("phase") == "execution"]
        returned, = [e for e in rows if e.get("event_type") == "node_returned"]
        committed, = [e for e in rows if e.get("event_type") == "state_committed"]
        if (
            any(e.get("run_id") != result.run_id for e in (returned, committed))
            or returned.get("payload_ref") != path.as_posix()
            or returned.get("attempt") != attempt or returned["seq"] >= committed["seq"]
        ):
            return None
        return_time = datetime.fromisoformat(returned["timestamp_utc"])
        commit_time = datetime.fromisoformat(committed["timestamp_utc"])
        return return_time if return_time.tzinfo and commit_time.tzinfo and return_time <= commit_time else None
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None


def plan_daily_review(goal, day, compact_evidence, fetch_commit):
    """Use verified artifact evidence, with model review limited to unresolved source criteria.

    The caller supplies the compact view only after render/digest and launch-chain checks.
    No per-run render or subjective layout observation is inferred.
    """
    checks = [
        CriterionEvidence(
            criterion_id=key, verdict="unknown", evidence=[],
            reason="The unchanged reviewed template and file receipts do not observe the rendered page.",
        )
        for key in ("criterion_2", "criterion_3")
    ]
    pending = ("criterion_1", "nonempty_trending")
    summary = {"source": "unverified", "visual": "not_observed"}
    try:
        if (
            fetch_commit is None or fetch_commit.tzinfo is None
            or fetch_commit.astimezone(ZoneInfo(goal.inputs["timezone"])).date() != day
        ):
            return DailyReviewPlan("source_review", tuple(checks), pending, {**summary, "reason": "fetch_day_unproven"})
        artifacts = compact_evidence["artifacts"]
        (source_idx, source), = [(i, a) for i, a in enumerate(artifacts) if a.get("source_node") == _SOURCE]
        (parsed_idx, parsed), = [(i, a) for i, a in enumerate(artifacts) if a.get("source_node") == "parse_trending"]
        (readback_idx, _), = [(i, a) for i, a in enumerate(artifacts) if a.get("source_node") == "read_html"]
        raw, output = source["output"], parsed["output"]
        content = raw["content"]
        if (
            source.get("capability") != _SOURCE_CAP
            or source.get("input_references") != {"url": {"literal": DAILY_URL}}
            or raw.get("url") != DAILY_URL or raw.get("truncated") is not False
            or not isinstance(content, str) or raw.get("extracted_bytes") != len(content.encode())
            or output.get("source_url") != DAILY_URL
            or output["as_of_local"] not in {
                day.isoformat(),
                f"{day.isoformat()} ({goal.inputs['timezone']})",
                f"{day.isoformat()} {goal.inputs['timezone']}",
            }
        ):
            raise ValueError("source contract not established")
        source_rows, report_rows = captured_daily_repositories(content), _report_rows(output["repos"])
        if source_rows != report_rows:
            return DailyReviewPlan("source_review", tuple(checks), pending, {
                **summary, "reason": "source_rows_differ", "captured_count": len(source_rows),
                "reported_count": len(report_rows),
            })
    except (AttributeError, KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        return DailyReviewPlan("source_review", tuple(checks), pending, {**summary, "reason": "unsupported_source"})

    refs = [f"/evidence/artifacts/{source_idx}/output/content",
            f"/evidence/artifacts/{parsed_idx}/output/repos",
            f"/evidence/artifacts/{readback_idx}/output/links_verified"]
    checks.append(CriterionEvidence(
        criterion_id="nonempty_trending", verdict="supported", evidence=refs,
        reason="The nonempty repository list matches the captured daily source and checked HTML links.",
    ))
    summary.update(source="matches_captured_snapshot", captured_count=len(source_rows),
                   captured_on=day.isoformat(), visual="not_observed")
    # Mondays sample just the semantic source criterion, not the whole report.
    if day.weekday() == 0:
        return DailyReviewPlan("sampled_source_review", tuple(checks), ("criterion_1",), summary)
    checks.append(CriterionEvidence(
        criterion_id="criterion_1", verdict="supported", evidence=refs,
        reason="The clock, repository order, language and counters match the captured daily source and saved artifact.",
    ))
    return DailyReviewPlan("deterministic", tuple(checks), (), summary)


def daily_source_review_evidence(compact, summary):
    """Retain source rows and delivery receipts, keeping evidence pointer indices stable."""
    keep = {_SOURCE, "parse_trending", "write_html", "read_html", "open_in_browser"}
    return {
        "artifacts": [
            a if a.get("source_node") in keep else {"source_node": a.get("source_node"), "omitted_from_source_review": True}
            for a in compact["artifacts"]
        ],
        "daily_source_check": summary,
    }
