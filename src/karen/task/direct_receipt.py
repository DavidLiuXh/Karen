"""Compile a proven, single-capability receipt without an LLM planning round.

Admission is intentionally fail-closed. A target identifier or a plausible URL
is not evidence. Only an exact target selected from the visible exchange and
a goal explicitly declaring an operation-only single-tool receipt is eligible.
The normal engine still validates, applies policy, asks approval, records the
effect, and resumes checkpoints.
"""
import re

from dynamic_graph import GraphSpec
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.graph.schemas import SchemaSpec

from ..context.passages import narrative
from ..tools import browser

_URL = re.compile(r"https?://[^\s<>\"\x60“”‘’、，。；！？]+", re.I)


def _visible_urls(conversation):
    if not isinstance(conversation, list) or not conversation:
        return set()
    urls = set()
    for message in conversation:
        if (not isinstance(message, dict) or message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str)):
            continue
        text = message["content"]
        if message["role"] == "assistant":
            text = narrative(text)
        for match in _URL.finditer(text):
            url = match.group()
            # The only unambiguous trim is an actual Markdown or parenthesized
            # enclosure. Ordinary ASCII punctuation may legitimately be URL data.
            if match.start() and text[match.start()-1] == "(" and url.endswith(")"):
                urls.add(url[:-1])
            else:
                urls.add(url)
    return urls


def _browser_graph(goal, registered, policy):
    if browser.CAPABILITY not in policy.allowed_tools or browser.CAPABILITY not in policy.allowed_side_effect_tools:
        return None
    capability = next((c for c in registered if c.kind == "tool" and c.name == browser.NAME
                       and c.version == browser.VERSION), None)
    if capability is None or "builtin.replace@1.0.0" not in policy.allowed_reducers:
        return None
    tool = browser.browser_open_urls_tool()
    declared = capability.to_dict()
    if (declared.get("read_only") is not False or
            declared.get("input_schema") != tool.input_schema or declared.get("output_schema") != tool.output_schema):
        return None
    if goal.output_schema != SchemaSpec.model_validate(tool.output_schema):
        return None
    inputs = goal.inputs
    if set(inputs) == {"urls"}:
        targets = inputs["urls"]
    elif set(inputs) == {"url"} and isinstance(inputs["url"], str):
        targets = [inputs["url"]]
    else:
        return None
    try:
        targets = browser.validated_urls(targets)
    except ToolCallError:
        return None
    if not set(targets) <= _visible_urls(goal.context.get("conversation")):
        return None
    # Use the exact proven, normalized batch. Literal binding is safe only
    # because all values are in the validated GoalSpec and visible exchange.
    return GraphSpec.model_validate({
        "dsl_version":"1.0",
        "state_fields":{"browser_launches":{
            "value_schema":browser.LAUNCHES_SCHEMA,"update_schema":browser.LAUNCHES_SCHEMA,
            "initial":{"literal":[]},"reducer":{"name":"builtin.replace","version":"1.0.0"}}},
        "nodes":[{"id":"open_selected_links","kind":"tool",
                  "capability":{"name":browser.NAME,"version":browser.VERSION},
                  "input_schema":tool.input_schema,"output_schema":tool.output_schema,
                  "input_bindings":{"urls":{"literal":targets}},
                  "depends_on":[],"writes":[{"field":"browser_launches","output_pointer":"/browser_launches"}]}],
        "outputs":{"browser_launches":{"source":"state","field":"browser_launches","pointer":""}},
    })


_COMPILERS = {browser.CAPABILITY: _browser_graph}


def compile_direct_receipt(goal, registered, policy):
    context = goal.context
    if (context.get("delivery_scope") != "receipt" or context.get("information_to_verify")
            or context.get("task_operation_evidence") or context.get("workflow")):
        return None
    capability = context.get("direct_receipt_capability")
    if not isinstance(capability,str) or capability not in _COMPILERS:
        return None
    return _COMPILERS[capability](goal,registered,policy)
