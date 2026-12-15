"""Compact schema references on the planner wire, expanded before engine validation."""

import json
import re
from copy import deepcopy

_SCHEMA_REF = {
    "type": "object",
    "properties": {"schema_ref": {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,63}$"}},
    "required": ["schema_ref"],
    "additionalProperties": False,
}

SCHEMA_WIRE_INSTRUCTION = """

For this response, registered tool/check nodes omit input_schema and output_schema;
the program supplies both from the registered capability. LLM nodes provide both schemas.
For repeated complete schemas, declare the schema once in graph.schema_catalog and use
{"schema_ref":"Name"} for any node input/output schema or state value/update schema.
Catalog entries are ordinary SchemaSpec documents. Use an inline schema for one-off
contracts. Use whole-field schema_ref in preference to repeating a schema.
A nested schema_ref may name a plain catalog schema with no local $ref or $defs.
"""


def compact_planner_instruction(instruction):
    # The engine's full-graph protocol spells out these clauses in both languages.
    # Karen hydrates registered contracts after generation under its compact protocol.
    for full_graph_rule in (
        "工具及check节点的 input_schema 和 output_schema 从能力目录原样复制，保留全部属性、required 和约束；"
        "不能因本节点绑定了可选参数而将其改为必填，也不能移除未绑定的可选属性。",
        "Copy tool and check input_schema and output_schema exactly from the capability catalog, "
        "preserving every property, required list, and constraint. Binding an optional parameter "
        "does not make it required; do not remove unbound optional properties. ",
        "工具 I/O Schema 从能力目录原样使用，",
        "Copy tool I/O schemas exactly from the capability catalog, ",
    ):
        instruction = instruction.replace(full_graph_rule, "")
    return instruction


def planner_wire_schema(schema):
    definitions = schema.get("$defs", {})
    if not {"GraphSpec", "NodeSpec", "StateField", "SchemaSpec"} <= definitions.keys():
        return schema
    wire = deepcopy(schema)
    definitions = wire["$defs"]
    schema_ref = {"$ref": "#/$defs/SchemaSpec"}
    definitions["GraphSpec"]["properties"]["schema_catalog"] = {
        "type": "object", "additionalProperties": schema_ref, "maxProperties": 64,
    }
    node = definitions["NodeSpec"]
    node["required"] = [key for key in node["required"] if key not in {"input_schema", "output_schema"}]
    # SchemaSpec itself is the inline branch. Each place that accepts a child
    # schema also accepts the wire alias; the engine never sees that alias.
    spec = definitions["SchemaSpec"]["properties"]
    for field in ("properties", "$defs", "defs", "items", "additionalProperties"):
        if field not in spec:
            continue
        def allow_alias(value):
            if isinstance(value, dict):
                if value == schema_ref:
                    return {"anyOf": [schema_ref, _SCHEMA_REF]}
                return {key: allow_alias(child) for key, child in value.items()}
            if isinstance(value, list):
                return [allow_alias(child) for child in value]
            return value
        spec[field] = allow_alias(spec[field])
    node["allOf"] = [{
        "if": {"properties": {"kind": {"const": "llm"}}, "required": ["kind"]},
        "then": {"required": ["input_schema", "output_schema"]},
    }]
    for definition, keys in (
        (node, ("input_schema", "output_schema")),
        (definitions["StateField"], ("value_schema", "update_schema")),
    ):
        for key in keys:
            definition["properties"][key] = {"anyOf": [schema_ref, _SCHEMA_REF]}
    return wire


def expand_planner_schemas(graph):
    if "schema_catalog" not in graph:
        return graph
    catalog = graph["schema_catalog"]
    if not isinstance(catalog, dict) or len(catalog) > 64:
        raise ValueError("Invalid planner schema catalog")

    # Bound expanded work, even when a short reply repeats aliases many times.
    visited = expanded_bytes = 0
    catalog_sizes = {}

    def schema_at(value, *, stack=(), nested=False, depth=0, plain=False):
        nonlocal visited, expanded_bytes
        visited += 1
        if depth > 32 or visited > 32768:
            raise ValueError("Planner schema expansion exceeds its limits")
        if not isinstance(value, dict):
            return value
        if "schema_ref" in value:
            name = value["schema_ref"]
            if (
                set(value) != {"schema_ref"} or not isinstance(name, str)
                or re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name) is None
                or name in stack
            ):
                raise ValueError("Unknown or indirect planner schema reference")
            definition = catalog.get(name)
            if not isinstance(definition, dict) or "schema_ref" in definition:
                raise ValueError("Unknown or indirect planner schema reference")
            if name not in catalog_sizes:
                catalog_sizes[name] = len(json.dumps(definition, ensure_ascii=False).encode("utf-8"))
            expanded_bytes += catalog_sizes[name]
            if expanded_bytes > 262144:
                raise ValueError("Planner schema expansion exceeds its limits")
            return schema_at(
                definition, stack=(*stack, name), nested=nested, depth=depth + 1,
                plain=plain or nested,
            )
        if plain and set(value) & {"$ref", "$defs", "ref", "defs"}:
            raise ValueError("Nested planner schema reference has a local reference scope")
        result = dict(value)
        for key in ("properties", "$defs", "defs"):
            if isinstance(value.get(key), dict):
                result[key] = {
                    name: schema_at(child, stack=stack, nested=True, depth=depth + 1, plain=plain)
                    for name, child in value[key].items()
                }
        for key in ("items", "additionalProperties"):
            if isinstance(value.get(key), dict):
                result[key] = schema_at(
                    value[key], stack=stack, nested=True, depth=depth + 1, plain=plain
                )
        return result

    def expand_entry(entry, keys):
        if not isinstance(entry, dict):
            return entry
        return {
            key: schema_at(value) if key in keys else value for key, value in entry.items()
        }

    expanded = {key: value for key, value in graph.items() if key != "schema_catalog"}
    nodes = graph.get("nodes")
    if isinstance(nodes, list):
        expanded["nodes"] = [expand_entry(node, ("input_schema", "output_schema")) for node in nodes]
    fields = graph.get("state_fields")
    if isinstance(fields, dict):
        expanded["state_fields"] = {
            key: expand_entry(field, ("value_schema", "update_schema")) for key, field in fields.items()
        }
    return expanded
