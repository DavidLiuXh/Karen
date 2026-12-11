"""Narrow admission for one reviewed daily report, not a general matcher."""
import re
from pathlib import Path
from zoneinfo import ZoneInfo

from dynamic_graph import GraphSpec
from dynamic_graph.graph.schemas import equivalent

from ..tools.trending import github_trending_renderer

DAILY_WORKFLOW_NAME = "github-trending-daily-html-page"
DAILY_SOURCE_GRAPH = "084f1393dbc5a346c29ec46ef943ccd99b7e5e17e7fae0c1b8a397b3f0326abd"

# Full match: scope, delivery directory and browser action must all be explicit.
_DAILY = re.compile(
    r"(?:请\s*)?(?:生成|制作)\s*(?:今天的|今日)\s*GitHub\s+Trending\s*"
    r"(?:中文日榜\s*HTML|中文\s*HTML\s*日榜)\s*[,，]\s*"
    r"保存到\s*/tmp\s*(?:[,，]\s*)?(?:并|然后)\s*(?:用浏览器打开|在浏览器中打开)[。.]?",
    re.IGNORECASE,
)


def is_daily_request(text: str) -> bool:
    return len(text) <= 160 and _DAILY.fullmatch(text.strip()) is not None


def use_daily_renderer(document, definition, request):
    """Replace only the reviewed renderer node before injecting worker time context."""
    if definition.source.get("graph_hash") != DAILY_SOURCE_GRAPH:
        raise ValueError("daily_workflow_contract_changed")
    tool = github_trending_renderer()
    key = f"{tool.name}@{tool.version}"
    if key not in request.policy.allowed_tools or key not in request.capabilities:
        raise ValueError("daily_renderer_not_authorized")
    matches = [n for n in document["nodes"] if n["id"] == "build_html" and n["kind"] == "llm"]
    if len(matches) != 1:
        raise ValueError("daily_renderer_node_missing")
    node = matches[0]
    if not equivalent(node["input_schema"], tool.input_schema) or not equivalent(node["output_schema"], tool.output_schema):
        raise ValueError("daily_renderer_schema_changed")
    node.pop("instruction")
    node.pop("model_role")
    node.update(kind="tool", capability={"name": tool.name, "version": tool.version},
                input_schema=tool.input_schema, output_schema=tool.output_schema)


def fixed_daily_graph(definition, request, graph):
    """Keep the reviewed graph and prohibit replacement of a prior delivery."""
    if (
        definition.proposal.name != DAILY_WORKFLOW_NAME
        or definition.source.get("graph_hash") != DAILY_SOURCE_GRAPH
        or definition.validation_errors
        or definition.proposal.fixed_inputs.get("timezone") != request.timezone
    ):
        raise ValueError("daily_workflow_contract_changed")

    document = graph.document()
    nodes = {node["id"]: node for node in document["nodes"]}
    day = request.received_at.astimezone(ZoneInfo(request.timezone)).date().isoformat()
    target = Path("/tmp").resolve() / f"github-trending-{day}.html"
    if (
        nodes["fetch_trending"]["input_bindings"]["url"] != {"literal": "https://github.com/trending?since=daily"}
        or nodes["build_html"].get("capability", {}).get("name") != "github.render_daily_trending"
        or nodes["write_html"]["input_bindings"]["path"] != {"literal": str(target)}
        or nodes["open_in_browser"]["depends_on"] != ["read_html"]
        or nodes["write_html"].get("capability", {}).get("name") != "file.write_text"
    ):
        raise ValueError("daily_workflow_delivery_changed")
    nodes["write_html"]["input_bindings"]["overwrite"] = {"literal": False}
    return GraphSpec.model_validate(document)
