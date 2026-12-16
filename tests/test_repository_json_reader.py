"""Regression tests for repository JSON reads and compatible archived graphs."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.graph.schemas import validate_value

from karen.tools import output_contracts, web


def project(data):
    return output_contracts.prefer_count_contracts(data, extra_tools={"web.read_page"})


@pytest.mark.parametrize(("blob", "raw"), [
    ("https://huggingface.co/publisher/model/blob/main/config.json",
     "https://huggingface.co/publisher/model/raw/main/config.json"),
    ("https://github.com/publisher/model/blob/main/configs/config.json",
     "https://raw.githubusercontent.com/publisher/model/main/configs/config.json"),
])
@pytest.mark.parametrize("raw_answer", ["json", "404", "html", "timeout"])
async def test_official_file_prefers_raw_and_falls_back_to_the_same_file(
    monkeypatch, blob, raw, raw_answer,
):
    calls = []
    config = '{"num_hidden_layers": 28}'

    async def fetch(data, context):
        url = data["url"]
        calls.append(url)
        assert context is ctx
        if url == raw and raw_answer == "404":
            raise ToolCallError("Web fetch HTTP 404")
        if url == raw and raw_answer == "timeout":
            raise TimeoutError
        is_raw_json = url == raw and raw_answer == "json"
        return {
            "url": url, "content_type": "application/json" if is_raw_json else "text/html",
            "fetched_at": "2026-12-15T00:00:00+00:00",
            "content": config if is_raw_json else f"<main><pre>{config}</pre></main>",
        }

    original = web.web_fetch_tool()
    monkeypatch.setattr(web, "web_fetch_tool", lambda **_: replace(original, handler=fetch))
    ctx = object()
    legacy = web.web_read_page_tool()
    assert (await legacy.handler({"url": blob}, ctx))["url"] == blob
    assert calls == [blob]
    calls.clear()
    reader = web.web_read_page_tool(prefer_repository_json=True)
    result = await reader.handler({"url": blob, "allow_unavailable": True}, ctx)
    assert calls == ([raw] if raw_answer == "json" else [raw, blob])
    assert result["url"] == calls[-1]
    assert json.loads(result["content"])["num_hidden_layers"] == 28
    assert reader.version == "1.1.0"
    validate_value(reader.output_schema, result)


@pytest.mark.parametrize("url", [
    "https://docs.example/publisher/model/blob/main/config.json",
    "http://huggingface.co/publisher/model/blob/main/config.json",
    "https://user@huggingface.co/publisher/model/blob/main/config.json",
    "https://huggingface.co/publisher/model/blob/main/../config.json",
    "https://huggingface.co/publisher/model/blob/main/%2e%2e/config.json",
    "https://huggingface.co/publisher/model/blob/main/config.json?download=true",
    "https://huggingface.co/publisher/model/blob/main/config.json#L1",
    "https://huggingface.co/publisher/model/tree/main",
    "https://github.com/publisher/model/blame/main/config.json",
])
def test_do_not_rewrite_nonstandard_or_non_file_urls(url):
    assert web._raw_repository_json_url(url) is None


async def test_repository_fetch_uses_supplied_fallback_and_never_reports_errors_as_evidence():
    blob = "https://huggingface.co/publisher/model/blob/main/config.json"
    raw = "https://huggingface.co/publisher/model/raw/main/config.json"
    alternate = "https://publisher.example/model/config.json"
    calls = []

    async def unavailable(data, ctx):
        calls.append(data["url"])
        raise ToolCallError("Web fetch HTTP 404", code="TOOL_HTTP_ERROR")

    result = await web._read_repository_json(
        SimpleNamespace(handler=unavailable),
        {"url": blob, "fallback_urls": [raw, alternate], "allow_unavailable": True}, object(),
    )
    assert calls == [raw, blob, alternate]
    assert result["content"] == ""
    assert result["fetch_error"] == {"code": "TOOL_HTTP_ERROR", "http_status": 404}


@pytest.mark.parametrize("name", ["web.read_page"])
def test_planner_prefers_new_versions_but_retains_legacy_for_old_policy_and_repair(name):
    def entry(version):
        return {"kind": "tool", "name": name, "version": version}

    data = {
        "allowed_capabilities": [entry("1.0.0"), entry("1.1.0")],
        "execution_constraints": {"allowed_tools": [f"{name}@1.0.0", f"{name}@1.1.0"]},
    }
    current = project(data)
    assert current["allowed_capabilities"] == [entry("1.1.0")]
    assert current["execution_constraints"]["allowed_tools"] == [f"{name}@1.1.0"]
    legacy_only = {**data, "allowed_capabilities": [entry("1.0.0")]}
    assert project(legacy_only) is legacy_only
    repair = {**data, "repair": {"previous_response": {"graph": {"nodes": [
        {"capability": {"name": name, "version": "1.0.0"}},
    ]}}}}
    assert project(repair) is repair
