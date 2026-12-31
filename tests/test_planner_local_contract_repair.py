"""Offline regression for exact planner transport and existing contract inheritance."""
import copy

import pytest
from dynamic_graph import ModelRequest, ModelResponse
from dynamic_graph.planning.prompts import resources
from dynamic_graph.planning.responses import PlanningResponse
from jsonschema import Draft202012Validator

from karen.model.models import KarenPlannerModel, _repair_data_contracts
from karen.model.planner_schemas import expand_planner_schemas, planner_wire_schema


def obj(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def state(schema, value=""):
    return {"value_schema": schema, "update_schema": schema, "initial": {"literal": value},
            "reducer": {"name": "builtin.replace", "version": "1.0.0"}}


def worker(identifier, ins, bindings, outs, writes, deps):
    return {"id": identifier, "kind": "llm", "model_role": "worker", "instruction": identifier,
            "input_schema": ins, "input_bindings": bindings, "output_schema": outs,
            "writes": writes, "depends_on": deps}


def sample():
    free = {"type": "string"}
    short = {"type": "string", "maxLength": 128}
    query = worker("derive_query", obj(), {}, obj(query={"schema_ref": "Short"}),
                   [{"field": "query", "output_pointer": "/query"}], [])
    retrieve = worker("read_sources", obj(query={"schema_ref": "Short"}),
                      {"query": {"source": "state", "field": "query", "pointer": ""}},
                      obj(result=free), [{"field": "result", "output_pointer": "/result"}],
                      ["derive_query"])
    return {"dsl_version": "1.0", "schema_catalog": {"Short": short},
            "state_fields": {"query": state(free), "result": state(free)},
            "nodes": [query, retrieve],
            "outputs": {"result": {"source": "state", "field": "result", "pointer": ""}}}


async def test_expand_nested_catalog_and_carry_existing_bound_without_graph_rewrite():
    graph = sample()
    payload = {"response_version": "1.0", "outcome": "graph", "graph": graph, "diagnostics": []}
    initial = copy.deepcopy(payload)
    input_goal = {"objective": "Find original sources", "success_criteria": [{"id": "proof"}],
                  "context": {"constraints": ["retain full evidence"]}}
    system, repair, schema, _ = resources("en")

    class Backend:
        calls = 0
        async def generate(self, request):
            self.calls += 1
            assert request.input_data["goal"] == input_goal
            Draft202012Validator(request.output_schema).validate(payload)
            return ModelResponse(payload)
    backend = Backend()
    result = await KarenPlannerModel(backend).generate(ModelRequest(
        "planner", system, repair, {"goal": input_goal, "allowed_capabilities": []}, schema
    ))
    assert backend.calls == 1
    normalized = PlanningResponse.model_validate(result.payload).graph.document()
    expected = PlanningResponse.model_validate({
        **payload, "graph": expand_planner_schemas(graph),
    }).graph.document()
    expected["state_fields"]["query"]["value_schema"]["maxLength"] = 128
    expected["state_fields"]["query"]["update_schema"]["maxLength"] = 128
    assert normalized == expected
    assert payload == initial


@pytest.mark.parametrize("escape", ["unknown", "siblings", "alias", "cycle", "local_defs"])
def test_nested_catalog_rejects_ambiguous_or_unsafe_forms(escape):
    graph = sample()
    schema = graph["nodes"][0]["output_schema"]["properties"]
    catalog = graph["schema_catalog"]
    if escape == "unknown":
        schema["query"]["schema_ref"] = "Unknown"
    elif escape == "siblings":
        schema["query"]["description"] = "must not silently disappear"
    elif escape == "alias":
        catalog["Short"] = {"schema_ref": "Other"}
    elif escape == "cycle":
        catalog["Short"] = obj(child={"schema_ref": "Short"})
    else:
        catalog["Short"] = {"$ref": "#/$defs/Text", "$defs": {"Text": {"type": "string"}}}
    with pytest.raises(ValueError):
        expand_planner_schemas(graph)


def test_reference_expansion_has_a_work_limit():
    # A compact binary expansion must not build an unbounded tree.
    graph = sample()
    entries = {"Leaf": {"type": "string"}}
    prev = "Leaf"
    for index in range(18):
        key = f"Level{index}"
        entries[key] = obj(left={"schema_ref": prev}, right={"schema_ref": prev})
        prev = key
    graph["schema_catalog"] = entries
    graph["nodes"][0]["output_schema"] = {"schema_ref": prev}
    with pytest.raises(ValueError, match="limits"):
        expand_planner_schemas(graph)


def test_aliases_supported_only_at_schema_positions():
    graph = sample()
    graph["nodes"][0]["input_bindings"] = {"literal_probe": {"literal": {"schema_ref": "Short"}}}
    graph["state_fields"]["query"]["initial"] = {"literal": {"schema_ref": "Short"}}
    expanded = expand_planner_schemas(graph)
    assert expanded["nodes"][0]["input_bindings"] == graph["nodes"][0]["input_bindings"]
    assert expanded["state_fields"]["query"]["initial"] == graph["state_fields"]["query"]["initial"]
    schema = planner_wire_schema(PlanningResponse.model_json_schema())
    Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize("unsafe", ["initial", "writer", "stricter_update", "no_existing_bound",
                                    "non_guaranteed_pointer", "unrelated"])
def test_inheritance_does_not_create_new_constraints_or_override_old_ones(unsafe):
    graph = expand_planner_schemas(sample())
    field = graph["state_fields"]["query"]
    if unsafe == "initial":
        field["initial"]["literal"] = "x" * 129
    elif unsafe == "writer":
        graph["nodes"][1]["writes"].append({"field": "query", "output_pointer": "/result"})
    elif unsafe == "stricter_update":
        field["update_schema"] = {"type": "string", "maxLength": 64}
    elif unsafe == "no_existing_bound":
        graph["nodes"][0]["output_schema"]["properties"]["query"].pop("maxLength")
    elif unsafe == "non_guaranteed_pointer":
        graph["nodes"][0]["output_schema"]["required"] = []
    else:
        graph["nodes"][1]["input_schema"]["properties"]["query"].pop("maxLength")
    assert _repair_data_contracts(graph, graph["nodes"], set())["query"] == field


@pytest.mark.parametrize("custom", [False,True])
async def test_planner_exact_presentation_policy_is_not_transmitted_twice(custom):
    import json
    from karen.prompt.prompts import ANSWER_PRESENTATION_INSTRUCTION, RESPONSE_INSTRUCTION, RESPONSE_EVIDENCE_INSTRUCTION
    from karen.model.prompts import FINAL_DELIVERY_PLANNING
    goal={"objective":"根据前面讨论解释金融概念","inputs":{},"context":{
          "response_instruction":RESPONSE_INSTRUCTION + ("\n额外的自定义要求。" if custom else ""),
          "conversation":[{"role":"user","content":"问题"},{"role":"assistant","content":"已有回答"},
                          {"role":"user","content":"进一步解释"}],
          "memory":{"m1":[{"memory":{"text":"来源"}}]}}}
    original=copy.deepcopy(goal)
    system,repair,schema,_=resources("en")
    class Capture:
        async def generate(self,request):
            self.request=request
            return ModelResponse({"response_version":"1.0","outcome":"graph","graph":sample(),"diagnostics":[]})
    base=Capture()
    await KarenPlannerModel(base).generate(ModelRequest("planner",system,repair,{"goal":goal,"allowed_capabilities":[]},schema))
    transmitted=base.request.input_data["goal"]["context"]["response_instruction"]
    assert goal==original
    assert ANSWER_PRESENTATION_INSTRUCTION in FINAL_DELIVERY_PLANNING
    if custom:
        assert transmitted==original["context"]["response_instruction"]
    else:
        assert transmitted.endswith(RESPONSE_EVIDENCE_INSTRUCTION)
        assert ANSWER_PRESENTATION_INSTRUCTION not in transmitted
        assert ANSWER_PRESENTATION_INSTRUCTION in base.request.system_instruction
        print("PLANNER-DEDUPE-BYTES",len(original["context"]["response_instruction"].encode()),len(transmitted.encode()))
