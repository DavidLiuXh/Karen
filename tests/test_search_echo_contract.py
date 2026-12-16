"""DeepSeek query echo length matches the published output contract."""
import json
import time
from types import SimpleNamespace

import httpx
import pytest
from dynamic_graph.graph.schemas import compatible, validate_value

from karen.tools import deepseek_web, output_contracts


project = output_contracts.prefer_count_contracts


async def test_real_query_echo_guarantees_cover_success_skip_and_failure():
    requests = []

    def respond(request):
        query = json.loads(request.content)["query"]
        requests.append(query)
        return httpx.Response(503) if query == "outage" else httpx.Response(200, json={"results": []})

    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        search, _ = deepseek_web.deepseek_web_tools(client, "fixture")
        followup = deepseek_web.deepseek_search_followup_tool(search)
        for legacy, queries in ((search, ["字" * 128]), (followup, ["字" * 128, "  ", "  outage  "])):
            tightened = output_contracts.echoed_query_version(legacy)
            bound = tightened.output_schema["properties"]["query"]
            assert compatible(bound, tightened.input_schema["properties"]["query"])
            assert compatible(tightened.output_schema, legacy.output_schema)
            assert tightened.version == "1.1.0"
            assert tightened.handler is legacy.handler
            for query in queries:
                ctx = SimpleNamespace(deadline=time.monotonic() + 5)
                result = await tightened.handler({"query": query}, ctx)
                validate_value(tightened.output_schema, result)
                assert result["query"] == (query if legacy is search else query.strip())
                assert ("search_error" in result) == (query.strip() == "outage")
    assert requests == ["字" * 128, "字" * 128, "outage"]


@pytest.mark.parametrize("name", ["deepseek.search", "deepseek.search_followup"])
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
