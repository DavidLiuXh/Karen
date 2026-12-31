"""Reviewed local transformations preserve the original graph and fail closed."""
from types import SimpleNamespace
from datetime import date
from pathlib import Path
from dataclasses import replace

import pytest
from dynamic_graph import ModelRequest, FakeModelClient
from karen.model.models import KarenWorkerModel
from karen.model.local_workers import parse_daily_snapshot, reviewed_local_workers, try_local_worker
from karen.tools.trending import github_trending_renderer
from karen.workflow.daily_acceptance import _report_rows, captured_daily_repositories

DAY="2026-12-31"
ZONE="Asia/Shanghai"
URL="https://github.com/trending?since=daily"
SOURCE="""# Trending
See what the GitHub community is most excited about today.
## fixture / alpha
A <literal> description
C# 1,010 22 Built by 5 stars today
## fixture / beta
No language specified.
100 3 Built by 10 stars today
You can’t perform that action at this time.
"""
PAGE={"url":URL,"title":"Trending", "content":SOURCE,"truncated":False,"extracted_bytes":len(SOURCE.encode())}
PARSE_SCHEMA=github_trending_renderer().input_schema["properties"]["trending_data"]
TEXT={"type":"string"}
REPORT_SCHEMA={"type":"object","properties":{"answer":TEXT,
    "evidence":{"type":"array","items":{"type":"object","properties":{"source":TEXT,"text":TEXT},"required":["source","text"],"additionalProperties":False}},
    "limitations":{"type":"array","items":{"type":"object","properties":{"description":TEXT},"required":["description"],"additionalProperties":False}}},
    "required":["answer","evidence","limitations"],"additionalProperties":False}
INPUT={"date":DAY,"timezone":ZONE,"_karen_user_timezone":ZONE,"page":PAGE}


def setup(monkeypatch,reviewed=True):
    monkeypatch.setattr("karen.model.local_workers.reviewed_daily_day",lambda *_:date.fromisoformat(DAY) if reviewed else None)
    graph=SimpleNamespace(nodes=[
        SimpleNamespace(id="parse_trending",kind="llm",instruction="approved parser",
                        output_schema=SimpleNamespace(document=lambda:PARSE_SCHEMA)),
        SimpleNamespace(id="final_report",kind="llm",instruction="approved receipt",
                        output_schema=SimpleNamespace(document=lambda:REPORT_SCHEMA)),
    ])
    return SimpleNamespace(inputs={"timezone":ZONE}),graph


def req(data=INPUT):
    return ModelRequest("worker","system","approved parser",data,PARSE_SCHEMA,node_can_retry=True)


def report_data(parsed):
    path=str(Path("/tmp").resolve()/f"github-trending-{DAY}.html")
    return {"date":DAY,"timezone":ZONE,"_karen_user_timezone":ZONE,
            "source_url":parsed["source_url"],"fetched_at":parsed["fetched_at"],"notes":parsed["notes"],
            "verification":{"path":path,"bytes_verified":1234,"links_verified":2},
            "browser_launch":{"path":path,"uri":Path(path).as_uri(),"launch_requested":True}}


async def test_local_workers_extract_report_and_keep_all_evidence(monkeypatch):
    goal,graph=setup(monkeypatch)
    client=FakeModelClient()
    worker=KarenWorkerModel(client)
    with reviewed_local_workers(goal,graph):
        parsed=await worker.generate(req())
        assert parsed.usage["input_tokens"]==parsed.usage["output_tokens"]==0
        assert _report_rows(parsed.payload["repos"])==captured_daily_repositories(SOURCE)
        assert parsed.payload["repos"][0]["description"]=="A <literal> description"
        assert parsed.payload["repos"][0]["language"]=="C#"
        assert parsed.payload["repos"][1]["language"]==""
        html=await github_trending_renderer().handler({"date":DAY,"timezone":ZONE,"trending_data":parsed.payload},None)
        assert "A &lt;literal&gt; description" in html["html"]
        result=await worker.generate(ModelRequest("worker","system","approved receipt",report_data(parsed.payload),REPORT_SCHEMA))
        assert result.usage["input_tokens"]==0 and "2 个仓库链接" in result.payload["answer"]
        assert "未显示语言：fixture/beta" in str(result.payload["limitations"])
        assert "打开请求" in result.payload["answer"] and "渲染成功" not in result.payload["answer"]
    assert not client.requests
    assert try_local_worker(req()) is None


@pytest.mark.parametrize("variant",["unreviewed","changed_instruction","wrong_schema","truncate","unknown_footer",
                                    "wrong_url","partial_row","multiple_descriptions","duplicate","date",
                                    "retry","source_size"])
async def test_uncertain_input_falls_back_to_original_model(monkeypatch,variant):
    goal,graph=setup(monkeypatch,reviewed=variant!="unreviewed")
    request=req()
    if variant=="changed_instruction":request=replace(request,task_instruction="only select Python")
    elif variant=="wrong_schema":request=replace(request,output_schema=REPORT_SCHEMA)
    elif variant=="retry":request=replace(request,node_attempt=2)
    elif variant=="date":request=replace(request,input_data={**INPUT,"date":"2026-12-30"})
    else:
        page=dict(PAGE)
        if variant=="truncate":page["truncated"]=True
        elif variant=="wrong_url":page["url"]="https://github.com/trending?since=weekly"
        elif variant=="source_size":page["extracted_bytes"]-=1
        elif variant in ("unknown_footer","partial_row","multiple_descriptions","duplicate"):
            content={"unknown_footer":SOURCE.rsplit("You can’t",1)[0],
                "partial_row":SOURCE.replace("100 3 Built by 10 stars today",""),
                "multiple_descriptions":SOURCE.replace("A <literal> description","first\nsecond"),
                "duplicate":SOURCE.replace("fixture / beta","fixture / alpha")}[variant]
            page.update(content=content,extracted_bytes=len(content.encode()))
        request=replace(request,input_data={**INPUT,"page":page})
    fallback=FakeModelClient([{"fallback":"retained"}])
    with reviewed_local_workers(goal,graph):
        response=await KarenWorkerModel(fallback).generate(request)
    assert response.payload=={"fallback":"retained"} and len(fallback.requests)==1


@pytest.mark.parametrize("variant",["missing_parse","wrong_count","wrong_path","unconfirmed","changed_notes"])
def test_delivery_receipt_requires_actual_matching_tool_outputs(monkeypatch,variant):
    goal,graph=setup(monkeypatch)
    with reviewed_local_workers(goal,graph):
        parsed=parse_daily_snapshot(PAGE,DAY,ZONE)
        if variant!="missing_parse":
            assert try_local_worker(req())
        data=report_data(parsed)
        if variant=="wrong_count":data["verification"]["links_verified"]=1
        elif variant=="wrong_path":data["browser_launch"]["path"]="/tmp/wrong.html"
        elif variant=="unconfirmed":data["browser_launch"]["launch_requested"]=False
        elif variant=="changed_notes":data["notes"]="unverified"
        report=ModelRequest("worker","system","approved receipt",data,REPORT_SCHEMA)
        assert try_local_worker(report) is None


async def test_local_scope_isolated_between_concurrent_runs(monkeypatch):
    import asyncio

    goal, graph = setup(monkeypatch)
    ready = asyncio.Event()
    done = asyncio.Event()

    async def reviewed():
        with reviewed_local_workers(goal, graph):
            assert try_local_worker(req()) is not None
            ready.set()
            await done.wait()
            assert try_local_worker(req()) is not None

    async def unrelated():
        await ready.wait()
        try:
            assert try_local_worker(req()) is None
        finally:
            done.set()

    await asyncio.gather(reviewed(), unrelated())
    assert try_local_worker(req()) is None


def test_local_workers_can_be_disabled(monkeypatch):
    goal, graph = setup(monkeypatch)
    monkeypatch.setenv("KAREN_REVIEWED_LOCAL_WORKERS", "off")
    with reviewed_local_workers(goal, graph):
        assert try_local_worker(req()) is None
