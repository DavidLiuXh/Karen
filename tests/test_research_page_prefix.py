import json
from dataclasses import replace
from functools import partial

import httpx
import pytest
from dynamic_graph import ModelRequest
from langchain_deepseek import ChatDeepSeek

import karen.model.models as models

SCHEMA = {"type": "object", "properties": {"coverage": {"type": "string"}},
          "required": ["coverage"], "additionalProperties": False}


@pytest.mark.parametrize("enabled", [True, False])
async def test_running_backend_preserves_research_content_and_json_contract(monkeypatch, enabled):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "isolated-test-key")
    monkeypatch.delenv("DEEPSEEK_API_BASE", raising=False)
    calls = []

    async def send(req):
        assert req.url.host == "api.deepseek.com"
        calls.append(json.loads(req.content))
        return httpx.Response(200, request=req, json={
            "id": "test-completion", "object": "chat.completion", "created": 1,
            "model": "deepseek-flash", "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": '{"coverage":"verified"}'},
            }],
        })

    data = {"pages": [
        {"url": "https://example.invalid/primary", "content": "原文引文与反例。" * 999},
        {"url": "https://example.invalid/secondary", "content": "保留编号与出处"},
    ]}
    initial = ModelRequest("worker", "Existing system", "Read evidence", data, SCHEMA)
    retry = replace(initial, task_instruction="Read evidence; correct output")
    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as http:
        monkeypatch.setattr(models, "ChatDeepSeek", partial(ChatDeepSeek, http_async_client=http))
        backend = models.deepseek_client(cache_research_page_prefix=enabled)
        adapter = models.KarenWorkerModel(backend)
        for request in (initial, retry, replace(initial, role="intent")):
            assert (await adapter.generate(request)).payload == {"coverage": "verified"}

    assert len(calls) == 3
    assert all(c["response_format"] == {"type": "json_object"} for c in calls)
    def request_body(call):
        # Schema message position differs across supported engine adapters.
        return next(m["content"] for m in call["messages"]
                    if m["role"] == "user" and m["content"].startswith("{"))

    for call, request in zip(calls, (initial, retry, replace(initial, role="intent"))):
        wire = request_body(call)
        assert json.loads(wire) == {"input_data": data, "task_instruction": request.task_instruction}
        assert wire.startswith('{"input_data":') is (enabled and request.role == "worker")
    if enabled:
        assert request_body(calls[1]).startswith(
            request_body(calls[0]).rsplit(', "task_instruction":', 1)[0]
        )


def test_older_adapter_still_starts_when_cache_requested(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "isolated-test-key")
    original = models.LangChainModelClient.__init__

    def before_cache(self, *, chat_model, model, mode, allow_json_mode, max_output_tokens):
        original(self, chat_model=chat_model, model=model, mode=mode,
                 allow_json_mode=allow_json_mode, max_output_tokens=max_output_tokens)

    monkeypatch.setattr(models.LangChainModelClient, "__init__", before_cache)
    assert "cache_research_page_prefix" not in models.deepseek_client(
        cache_research_page_prefix=True
    ).metadata
