"""V2 only binds the enabled, reviewed daily flow for a complete request."""
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from dynamic_graph import ExecutionPolicy

from karen.workflow import ReusableWorkflows, WorkflowRequest
from karen.workflow.fixed_daily import (
    DAILY_SOURCE_GRAPH,
    DAILY_WORKFLOW_NAME,
    fixed_daily_graph,
    is_daily_request,
)

REQUEST = "生成今天的 GitHub Trending 中文日榜 HTML，保存到 /tmp 并用浏览器打开"
NOW = datetime(2026, 12, 10, 19, tzinfo=UTC)


@pytest.mark.parametrize("text", [
    REQUEST,
    "请制作今日 GitHub Trending 中文 HTML 日榜，保存到 /tmp，然后在浏览器中打开。",
])
def test_complete_daily_request(text):
    assert is_daily_request(text)


@pytest.mark.parametrize("text", [
    REQUEST.replace("日榜", "周榜"),
    REQUEST.replace("今天", "昨天"),
    REQUEST.replace("HTML", "Markdown"),
    REQUEST.replace("/tmp", "/tmp/custom.html"),
    REQUEST.replace("并用浏览器打开", ""),
    REQUEST + "，顺便发到微信",
    REQUEST + "（只看 Python）",
    "继续上一次任务，把这个也做了。" + REQUEST,
])
def test_compound_or_different_requests_stay_on_ordinary_route(text):
    assert not is_daily_request(text)


def request(**updates):
    defaults = dict(
        text=REQUEST, request_id="fixture", conversation_id="fixture",
        received_at=NOW, timezone="Asia/Shanghai", policy=ExecutionPolicy(allowed_tools=["demo.read@1"]),
        capabilities=["demo.read@1"], standalone=True,
    )
    return WorkflowRequest(**{**defaults, **updates})


@pytest.mark.parametrize("mode,updates,status", [
    ("on", {}, "matched"),
    ("off", {}, "no_match"),
    ("shadow", {}, "no_match"),
    ("on", {"standalone": False}, "no_match"),
    ("on", {"pending": {"workflow_id": "other"}}, "no_match"),
    ("on", {"capabilities": []}, "no_match"),
    ("on", {"policy": ExecutionPolicy()}, "no_match"),
])
async def test_uses_reviewed_enabled_storage_and_no_matching_model(tmp_path, monkeypatch, mode, updates, status):
    service = ReusableWorkflows(root_dir=tmp_path / "store", runs_dir=tmp_path / "runs",
                                model=None, fixed_daily_mode=mode)
    loaded = []

    def load(name):
        loaded.append(name)
        return SimpleNamespace(workflow_id="a" * 32, version=1, required_capabilities=["demo.read@1"],
                               required_side_effect_tools=[])

    monkeypatch.setattr(service.storage, "load_enabled_named", load)
    if updates.get("pending"):
        # Verify the fixed route explicitly; pending work is handled by the
        # ordinary matcher even when new matching is disabled.
        assert await service._resolve_fixed_daily(request(**updates)) is None
        assert not loaded
        return
    from test_workflow import graph
    from dynamic_graph import GoalSpec

    monkeypatch.setattr("karen.workflow.service.instantiate", lambda *args, **kwargs: (
        GoalSpec(objective="Daily fixture"), graph(), {}, [],
    ))
    monkeypatch.setattr("karen.workflow.service.fixed_daily_graph", lambda definition, req, graph: graph)
    result = await service.resolve(request(**updates))
    assert result.status == status
    assert loaded == ([] if mode == "off" or updates.get("standalone") is False else [
        DAILY_WORKFLOW_NAME,
    ])


@pytest.mark.parametrize("failure", [ValueError("workflow_unavailable"), TimeoutError(), OSError()])
async def test_missing_template_falls_back_without_a_tool(tmp_path, monkeypatch, failure):
    service = ReusableWorkflows(root_dir=tmp_path / "store", runs_dir=tmp_path / "runs",
                                model=None, fixed_daily_mode="on")

    def unavailable(*args):
        raise failure

    monkeypatch.setattr(service.storage, "load_enabled_named", unavailable)
    assert (await service.resolve(request())).status == "no_match"


def raw_delivery():
    return {"nodes": [
        {"id": "fetch_trending", "input_bindings": {"url": {"literal": "https://github.com/trending?since=daily"}}},
        {"id": "build_html", "capability": {"name": "github.render_daily_trending"}},
        {"id": "write_html", "capability": {"name": "file.write_text"},
         "input_bindings": {"path": {"literal": str(Path("/tmp").resolve() / "github-trending-2026-12-11.html")},
                            "overwrite": {"literal": True}}},
        {"id": "open_in_browser", "depends_on": ["read_html"]},
    ]}


def definition(**overrides):
    return SimpleNamespace(**{
        "source": {"graph_hash": DAILY_SOURCE_GRAPH}, "validation_errors": [],
        "proposal": SimpleNamespace(name=DAILY_WORKFLOW_NAME, fixed_inputs={"timezone": "Asia/Shanghai"}),
        **overrides,
    })


def test_fixed_graph_uses_local_date_preserves_dependency_and_disables_overwrite(monkeypatch):
    raw = raw_delivery()
    monkeypatch.setattr("karen.workflow.fixed_daily.GraphSpec.model_validate", lambda document: document)
    result = fixed_daily_graph(definition(), request(), SimpleNamespace(document=lambda: raw))
    assert result["nodes"][2]["input_bindings"]["overwrite"] == {"literal": False}
    assert result["nodes"][3]["depends_on"] == ["read_html"]


@pytest.mark.parametrize("change", ["source", "timezone", "delivery_path", "missing_renderer", "browser_order"])
def test_drifted_graph_or_timezone_cannot_use_fixed_route(change):
    raw = raw_delivery()
    d, req = definition(), request()
    if change == "source":
        d.source["graph_hash"] = "changed"
    elif change == "timezone":
        req = request(timezone="America/New_York")
    elif change == "delivery_path":
        raw["nodes"][2]["input_bindings"]["path"] = {"literal": "/tmp/another.html"}
    elif change == "missing_renderer":
        raw["nodes"][1].pop("capability")
    else:
        raw["nodes"][3]["depends_on"] = ["write_html"]
    with pytest.raises(ValueError):
        fixed_daily_graph(d, req, SimpleNamespace(document=lambda: raw))


@pytest.mark.parametrize("configured,expected", [
    (None, "on"), ("on", "on"), ("off", "off"), ("shadow", "shadow"), ("invalid", "off"),
])
def test_cli_daily_startup_mode(monkeypatch, tmp_path, configured, expected):
    from karen.cli import create_workflows

    monkeypatch.setenv("HOME", str(tmp_path))
    if configured is None:
        monkeypatch.delenv("KAREN_DAILY_TRENDING_FAST_PATH", raising=False)
    else:
        monkeypatch.setenv("KAREN_DAILY_TRENDING_FAST_PATH", configured)
    engine = SimpleNamespace(config=SimpleNamespace(runs_dir=tmp_path / "runs"))
    assert create_workflows(None, engine, None).fixed_daily_mode == expected
