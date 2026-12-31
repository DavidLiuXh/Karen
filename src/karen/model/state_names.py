"""Local alpha-renaming of a planner state symbol that collides with a node ID."""
import re
from copy import deepcopy

_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,63}$")


def separate_state_names(graph):
    """Return a structurally equivalent graph and number of renamed fields.

    Only valid declared state names colliding with valid unique node IDs are
    changed. State references have an explicit discriminator; literal data,
    node IDs, dependency edges, schemas and tool inputs are untouched. The
    engine still validates every reference and executes the normal policy.
    """
    fields, nodes, outputs = (graph.get(k) for k in ("state_fields", "nodes", "outputs"))
    if not isinstance(fields, dict) or not isinstance(nodes, list) or not isinstance(outputs, dict):
        return graph, 0
    if not all(isinstance(name, str) and _NAME.fullmatch(name) for name in fields):
        return graph, 0
    if not all(isinstance(node, dict) and isinstance(node.get("id"), str)
               and _NAME.fullmatch(node["id"]) and isinstance(node.get("input_bindings"), dict)
               and isinstance(node.get("writes"), list)
               and all(isinstance(write, dict) for write in node["writes"]) for node in nodes):
        return graph, 0
    identifiers = {node["id"] for node in nodes}
    if len(identifiers) != len(nodes):
        return graph, 0
    occupied = set(fields) | identifiers
    mapping = {}
    for name in fields:
        if name not in identifiers:
            continue
        for i in range(len(occupied) + 1):
            suffix = "" if i == 0 else f"_{i}"
            candidate = ("state_" + name)[:64-len(suffix)] + suffix
            if candidate not in occupied:
                mapping[name] = candidate
                occupied.add(candidate)
                break
    if not mapping:
        return graph, 0
    repaired = deepcopy(graph)
    repaired["state_fields"] = {mapping.get(name, name): value
                                for name, value in repaired["state_fields"].items()}

    def rewrite_reference(binding):
        if (isinstance(binding, dict) and set(binding) == {"source", "field", "pointer"}
                and binding["source"] == "state" and isinstance(binding["field"], str)):
            binding["field"] = mapping.get(binding["field"], binding["field"])

    for node in repaired["nodes"]:
        for binding in node["input_bindings"].values():
            rewrite_reference(binding)
        for write in node["writes"]:
            if isinstance(write.get("field"), str):
                write["field"] = mapping.get(write["field"], write["field"])
    for binding in repaired["outputs"].values():
        rewrite_reference(binding)
    return repaired, len(mapping)
