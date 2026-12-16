"""Versioned guarantees that the existing tool handlers already satisfy."""
from copy import deepcopy
from dataclasses import replace


COUNT_CONTRACT_VERSION = "1.1.0"
_LEGACY_VERSION = "1.0.0"
_ECHO_QUERY_TOOLS = {"deepseek.search", "deepseek.search_followup"}
_COUNT_PATHS = {
    "file.verify_html": (
        ("properties", "bytes_verified"),
        ("properties", "links_verified"),
    ),
    "deepseek.fetch_search_results": (
        ("properties", "pages", "items", "properties", "extracted_bytes"),
    ),
    "deepseek.fetch_research_evidence": (
        ("properties", "pages", "items", "properties", "extracted_bytes"),
    ),
}


def nonnegative_counts_version(definition):
    """Retain the old capability for saved workflows and interrupted runs."""
    if definition.version != _LEGACY_VERSION or definition.name not in _COUNT_PATHS:
        return None
    output = deepcopy(definition.output_schema)
    for path in _COUNT_PATHS[definition.name]:
        field = output
        for part in path:
            field = field[part]
        if field.get("type") != "integer" or "minimum" in field:
            raise ValueError("Unexpected count contract")
        field["minimum"] = 0
    return replace(definition, version=COUNT_CONTRACT_VERSION, output_schema=output)


def prefer_count_contracts(data, *, extra_tools=()):
    """Show new contracts to new planners, retaining any old graph under repair."""
    catalog = data.get("allowed_capabilities")
    if not catalog:
        return data
    upgraded = {c["name"] for c in catalog if c.get("kind") == "tool"
                and c.get("version") == COUNT_CONTRACT_VERSION
                and c.get("name") in (_COUNT_PATHS.keys() | _ECHO_QUERY_TOOLS)}
    legacy_keys = {(name, _LEGACY_VERSION) for name in upgraded}

    def graph_references(response):
        graph = response.get("graph") if isinstance(response, dict) else None
        nodes = graph.get("nodes") if isinstance(graph, dict) else None
        if not isinstance(nodes, list):
            return set()
        return {(r.get("name"), r.get("version"))
                for node in nodes if isinstance(node, dict)
                if isinstance(r := node.get("capability"), dict)
                and isinstance(r.get("name"), str) and isinstance(r.get("version"), str)}

    legacy_keys.update(
        (c["name"], _LEGACY_VERSION) for c in catalog
        if c.get("kind") == "tool" and c.get("version") == COUNT_CONTRACT_VERSION
        and c.get("name") in extra_tools
    )
    repair = data.get("repair") or {}
    hidden = legacy_keys - graph_references(repair.get("previous_response"))
    if not hidden:
        return data
    projected = {**data, "allowed_capabilities": [
        c for c in catalog if (c.get("name"), c.get("version")) not in hidden
    ]}
    hidden_strings = {f"{name}@{version}" for name, version in hidden}
    policy = data.get("execution_constraints")
    if isinstance(policy, dict) and isinstance(policy.get("allowed_tools"), list):
        projected["execution_constraints"] = {
            **policy, "allowed_tools": [key for key in policy["allowed_tools"] if key not in hidden_strings],
        }
    if isinstance(data.get("examples"), list):
        projected["examples"] = [
            ex for ex in data["examples"] if not graph_references(ex.get("response")) & hidden
        ]
    return projected


def echoed_query_version(definition):
    """Publish the bounds already guaranteed by the query echo."""
    if definition.version != _LEGACY_VERSION or definition.name not in _ECHO_QUERY_TOOLS:
        return None
    output = deepcopy(definition.output_schema)
    # search echoes verbatim; followup strips and its input allows the skip sentinel.
    output["properties"]["query"] = deepcopy(definition.input_schema["properties"]["query"])
    return replace(definition, version=COUNT_CONTRACT_VERSION, output_schema=output)
