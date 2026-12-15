from copy import deepcopy
import json
from types import SimpleNamespace
import time

import httpx
import pytest
from dynamic_graph import DynamicGraphEngine, ExecutionPolicy, FakeModelClient, ModelBindings, ModelRequest
from dynamic_graph.graph.schemas import SchemaError, compatible, validate_value

from karen.model.models import KarenPlannerModel
from karen.tools.deepseek_web import (
    deepseek_fetch_research_evidence_tool, deepseek_fetch_search_results_tool, deepseek_web_tools,
)
from karen.tools.file_verify import file_verify_html_tool
from karen.tools.output_contracts import nonnegative_counts_version


def context():
    return SimpleNamespace(cancellation_token=SimpleNamespace(cancelled=False),
                           deadline=time.monotonic() + 10)


async def test_receipt_new_numeric_bounds_keep_old_snapshot_and_same_handler(tmp_path):
    legacy = file_verify_html_tool(root=tmp_path)
    new = nonnegative_counts_version(legacy)
    assert new.version == "1.1.0" and legacy.version == "1.0.0"
    assert legacy.handler is new.handler and legacy.input_schema == new.input_schema
    assert "minimum" not in legacy.output_schema["properties"]["bytes_verified"]
    models = ModelBindings(FakeModelClient(), FakeModelClient())
    engine = DynamicGraphEngine(models=models)
    engine.register_tool(legacy)
    saved = ExecutionPolicy(allowed_tools=["file.verify_html@1.0.0"])
    original = engine._registry.snapshot(saved)
    engine.register_tool(new)
    # The registry filters by the saved policy before hashing, just as resume does.
    after = engine._registry.snapshot(saved)
    assert after.snapshot_hash == original.snapshot_hash and after.catalog() == original.catalog()
    assert compatible(new.output_schema, legacy.output_schema)
    page = tmp_path / "report.html"
    page.write_text("<html><body>fixture</body></html>")
    value = await new.handler({"path": str(page)}, context())
    assert value == await legacy.handler({"path": str(page)}, context())
    assert value["links_verified"] == 0
    validate_value(new.output_schema, value)
    validate_value(legacy.output_schema, {**value, "links_verified": -1})
    with pytest.raises(SchemaError):
        validate_value(new.output_schema, {**value, "links_verified": -1})


@pytest.mark.parametrize("research", [False, True])
async def test_page_result_contract_keeps_success_and_zero_on_fetch_error(research):
    good, bad = "https://example.org/good", "https://example.org/bad"
    def respond(request):
        url = json.loads(request.content)["url"]
        if url == bad:
            return httpx.Response(404)
        assert url == good
        return httpx.Response(200, json={"title": "Fixture", "content": "合成内容"})
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        search, fetch = deepseek_web_tools(client, "fake")
        batch = deepseek_fetch_search_results_tool(search, fetch)
        legacy = deepseek_fetch_research_evidence_tool(batch) if research else batch
        new = nonnegative_counts_version(legacy)
        data = {"results": [
            {"title": "Fixture", "url": url, "content": "x", "score": 1}
            for url in (good, bad)
        ]}
        if research:
            data["focus"] = "合成"
        response = await new.handler(data, context())
    assert [page["extracted_bytes"] for page in response["pages"]] == [len("合成内容".encode()), 0]
    assert new.handler is legacy.handler and new.input_schema == legacy.input_schema
    assert compatible(new.output_schema, legacy.output_schema)
    validate_value(new.output_schema, response)
    negative = deepcopy(response)
    negative["pages"][0]["extracted_bytes"] = -1
    validate_value(legacy.output_schema, negative)
    with pytest.raises(SchemaError):
        validate_value(new.output_schema, negative)


@pytest.mark.parametrize(("upgraded", "old_repair", "expected"), [
    (True, False, ["1.1.0"]),
    (True, True, ["1.0.0", "1.1.0"]),
    (False, False, ["1.0.0"]),
])
async def test_planner_prefers_new_only_when_available_and_keeps_legacy_repairs(
    upgraded, old_repair, expected,
):
    name = "file.verify_html"
    versions = ["1.0.0", "1.1.0"] if upgraded else ["1.0.0"]
    old_graph = {"graph": {"nodes": [{"capability": {"name": name, "version": "1.0.0"}}]}}
    data = {"goal": {}, "allowed_capabilities": [
        {"kind": "tool", "name": name, "version": version} for version in versions
    ], "execution_constraints": {"allowed_tools": [f"{name}@{v}" for v in versions]},
        "examples": [{"response": old_graph}, {"response": {"outcome": "blocked"}}]}
    if old_repair:
        data["repair"] = {"previous_response": old_graph, "attempt": 2}
    model = FakeModelClient([{"outcome": "blocked"}])
    await KarenPlannerModel(model).generate(ModelRequest("planner", "", "", data, {}))
    sent = model.requests[0].input_data
    assert [x["version"] for x in sent["allowed_capabilities"]] == expected
    assert sent["execution_constraints"]["allowed_tools"] == [f"{name}@{v}" for v in expected]
    assert len(sent["examples"]) == (1 if expected == ["1.1.0"] else 2)
    assert len(data["allowed_capabilities"]) == len(versions)
