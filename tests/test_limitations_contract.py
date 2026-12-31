import json

import pytest
from dynamic_graph import GoalSpec, RunResult
from dynamic_graph.graph.schemas import SchemaError, validate_value
from karen.intent.recognizer import GoalDraft
from karen.model.response import format_result


LIMITS = ["附录未公开。", "两份样本口径不同。"]


@pytest.mark.parametrize("draft_schema", [{}, {"output_schema": None}])
def test_goal_and_draft_preserve_installed_default_and_allow_flat_items(draft_schema):
    goal = GoalSpec(objective="核对公开资料")
    draft = GoalDraft(objective="核对公开资料", success_criteria=["交付可核实的材料"], **draft_schema)
    assert goal.output_schema == draft.output_schema
    schema = goal.output_schema.document()
    schema["properties"]["limitations"] = {"type": "array", "items": {"type": "string"}}
    flat = GoalSpec(objective="核对公开资料", output_schema=schema)
    output = {"answer": "已有发现。", "evidence": [], "limitations": LIMITS}
    validate_value(flat.output_schema, output)
    with pytest.raises(SchemaError):
        validate_value(flat.output_schema, {**output, "limitations": [{"description": LIMITS[0]}]})


@pytest.mark.parametrize("status,complete", [("COMPLETED", True), ("FAILED", False)])
def test_legacy_and_string_limitations_render_identically(status, complete):
    text = "已核对。正文已说明的限制。"
    limitations = [*LIMITS, LIMITS[0], "正文已说明的限制。", "INTERNAL_STATUS_CODE"]
    outputs = {
        "answer": text,
        "evidence": [{"source": "https://example.org/report", "text": "公开报告"}],
        "limitations": limitations,
    }
    direct = RunResult(run_id="current", execution_status=status, output_complete=complete,
                       outputs=outputs)
    old = direct.model_copy(update={"outputs": {
        **outputs, "limitations": [{"description": line} for line in limitations],
    }})
    before = json.loads(direct.model_dump_json())
    rendered = format_result(direct)
    assert rendered == format_result(old)
    for limitation in LIMITS:
        assert rendered.count(limitation) == 1
    assert rendered.index(LIMITS[0]) < rendered.index(LIMITS[1])
    assert rendered.count("正文已说明的限制。") == 1
    assert "INTERNAL_STATUS_CODE" not in rendered
    assert "https://example.org/report" in rendered
    assert before == json.loads(direct.model_dump_json())


@pytest.mark.parametrize("items", [
    [], ["first", {"description": "second"}], ["first", 42], [{"description": 42}],
])
def test_nonstandard_or_empty_limits_stay_out_of_the_narrative(items):
    result = RunResult(run_id="custom", execution_status="COMPLETED", output_complete=True,
                       outputs={"answer": "答案。", "limitations": items})
    assert format_result(result) == "答案。"


def test_explicit_custom_limitations_schema_is_not_replaced():
    from dynamic_graph.graph.schemas import SchemaSpec

    custom = {
        "type": "object", "additionalProperties": False, "required": ["limitations"],
        "properties": {"limitations": {
            "type": "array", "items": {
                "type": "object",
                "properties": {"description": {"type": "string"}, "source": {"type": "string"}},
                "required": ["description", "source"], "additionalProperties": False,
            },
        }},
    }
    draft = GoalDraft(objective="保留用户字段", success_criteria=["交付来源"],
                      output_schema=custom)
    assert draft.output_schema == SchemaSpec.model_validate(custom)


@pytest.mark.parametrize("payload", [
    ["plain", 42], ["plain", {"description": "old"}],
    [{"description": "extra", "source": "https://example.org"}],
])
async def test_legacy_adapter_does_not_turn_invalid_output_into_valid_output(payload):
    from dynamic_graph import FakeModelClient, ModelRequest
    from karen.model.models import LEGACY_LIMITATION_SCHEMA, KarenWorkerModel

    schema = GoalSpec(objective="报告").output_schema.document()
    schema["properties"]["limitations"] = LEGACY_LIMITATION_SCHEMA
    request = ModelRequest("worker", "system", "task", {}, schema)
    original = {"answer": "答案", "evidence": [], "limitations": payload}
    backend = FakeModelClient([original])
    response = await KarenWorkerModel(backend).generate(request)
    assert response.payload == original
    with pytest.raises(SchemaError):
        validate_value(schema, response.payload)
    assert schema["properties"]["limitations"] == LEGACY_LIMITATION_SCHEMA


async def test_legacy_adapter_leaves_rich_limitation_objects_and_instructions_alone():
    from dynamic_graph import FakeModelClient, ModelRequest
    from karen.model.models import KarenWorkerModel

    schema = GoalSpec(objective="结构化报告").output_schema.document()
    schema["properties"]["limitations"]["items"] = {
        "type": "object", "properties": {
            "description": {"type": "string"}, "source": {"type": "string"},
        }, "required": ["description", "source"], "additionalProperties": False,
    }
    payload = {"answer": "答案", "evidence": [], "limitations": [
        {"description": "缺少样本", "source": "https://example.org/report"},
    ]}
    request = ModelRequest("worker", "system", "task", {}, schema)
    backend = FakeModelClient([payload])
    response = await KarenWorkerModel(backend).generate(request)
    assert backend.requests[0].output_schema == schema
    assert backend.requests[0].task_instruction == "task"
    assert response.payload == payload
