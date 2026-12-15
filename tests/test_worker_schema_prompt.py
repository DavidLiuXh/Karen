from dataclasses import replace

import pytest
from dynamic_graph import FakeModelClient, ModelRequest, ModelResponse
from jsonschema import Draft202012Validator

from karen.model.models import KarenWorkerModel, WORKER_SCHEMA_RULE


@pytest.mark.parametrize("role", ["worker", "planner", "intent", "memory_rerank"])
async def test_worker_adds_one_system_rule_only_and_does_not_touch_provider_output(role):
    schema = {
        "type": "object",
        "required": ["coverage"],
        "properties": {"coverage": {"type": "string"}},
        "additionalProperties": False,
    }
    req = ModelRequest(role, "Existing system", "Extract evidence",
                       {"pages": ["A source"]}, schema, timeout_seconds=7)
    provider_output = {"coverage": "One page", "note": "Extra output still fails validation"}
    backend = FakeModelClient([ModelResponse(provider_output)])
    worker = KarenWorkerModel(backend)

    result = await worker.generate(req)

    sent = backend.requests[0]
    if role == "worker":
        assert sent == replace(req, system_instruction=f"Existing system\n{WORKER_SCHEMA_RULE}")
        assert sent.system_instruction.count(WORKER_SCHEMA_RULE) == 1
    else:
        assert sent is req
    assert result.payload == provider_output
    assert [error.validator for error in Draft202012Validator(schema).iter_errors(result.payload)] == [
        "additionalProperties"
    ]
