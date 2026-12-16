import asyncio
import io
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from dynamic_graph import (
    CancellationToken, DynamicGraphEngine, EngineConfig, ExecutionPolicy, FakeModelClient,
    GoalSpec, GraphSpec, ModelBindings, ToolDispatch,
)
from dynamic_graph.execution.errors import ToolCallError
from jsonschema import validate

from karen import IntentSession
from karen.model.response import committed_file_operations
from karen.task.manager import TaskManager
from karen.task.resources import ExecutionResources
from karen.task.storage import MAX_FILE_BYTES, TaskStore
from karen.tools import pdf_download as pdf

GOOD = b"%PDF-1.7\nsynthetic\n%%EOF\n"


def context():
    return SimpleNamespace(deadline=time.monotonic()+5, cancellation_token=CancellationToken())


class Body(httpx.AsyncByteStream):
    def __init__(self, data):
        self.data = data

    async def __aiter__(self):
        yield self.data


@pytest.mark.parametrize(("data", "kind", "expected", "limit"), [
    (GOOD, "application/pdf", None, 1024),
    (GOOD, "application/octet-stream", None, 1024),
    (b"<html>sign-in</html>", "application/pdf", "not_pdf", 1024),
    (GOOD, "text/html", "not_pdf", 1024),
    (b"%PDF-1.7\nmissing trailer", "application/pdf", "invalid_pdf", 1024),
    (GOOD, "application/pdf", "too_large", 10),
])
async def test_validate_streamed_pdf(data, kind, expected, limit):
    with io.BytesIO() as output:
        response = httpx.Response(200, headers={"content-type": kind}, stream=Body(data))
        if expected:
            with pytest.raises(pdf._Unavailable, match=expected):
                await pdf._stream_pdf(response, output, context(), limit)
        else:
            assert await pdf._stream_pdf(response, output, context(), limit) == len(data)
            assert output.getvalue() == data


@pytest.mark.parametrize("url", [
    "http://example.org/a.pdf", "https://a:b@example.org/a.pdf",
    "https://example.org:444/a.pdf", "https://example.org/a\n.pdf",
])
def test_nonpublic_url_forms_are_rejected(url):
    with pytest.raises(pdf._Unavailable, match="not_public_https"):
        pdf._url(url)


async def test_dns_rejects_nonpublic_and_mixed_addresses(monkeypatch):
    async def dns(*_a, **_kw):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 443)),
            (socket.AF_INET, socket.SOCK_STREAM, 0, "", ("127.0.0.1", 443)),
        ]
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", dns)
    with pytest.raises(pdf._Unavailable, match="not_public_https"):
        await pdf._public_ips("public.example")


async def test_redirect_is_rechecked_and_connection_uses_pinned_ip(monkeypatch):
    seen = []
    original = httpx.AsyncClient
    async def dns(host):
        if host != "publisher.example":
            raise pdf._Unavailable("not_public_https")
        return ("93.184.216.34",)
    def respond(request):
        seen.append(request)
        assert request.url.host == "93.184.216.34"
        assert request.headers["Host"] == "publisher.example"
        assert request.extensions["sni_hostname"] == "publisher.example"
        assert "cookie" not in request.headers and "Authorization" not in request.headers
        return httpx.Response(302, headers={"location":"https://127.0.0.1/a.pdf"})
    monkeypatch.setattr(pdf, "_public_ips", dns)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: original(
        transport=httpx.MockTransport(respond), **kw,
    ))
    with io.BytesIO() as output, pytest.raises(pdf._Unavailable, match="not_public_https"):
        await pdf._fetch_pdf("https://publisher.example/test.pdf", output, context(), 1024)
    assert len(seen) == 1


async def test_download_names_do_not_overwrite_and_no_failed_or_temp_files(tmp_path):
    target = tmp_path / "output"
    target.mkdir()
    (target / "paper.pdf").write_bytes(b"untouched")

    async def fetch(url, stream, _context, _max):
        if "bad" in url:
            stream.write(b"partial")
            raise pdf._Unavailable("access_required")
        return stream.write(GOOD)
    tool = pdf.pdf_download_tool(tmp_path, fetch=fetch)
    data = {"path": str(target), "documents": [
        {"title":"paper", "urls":["https://example.org/bad", "https://example.org/good"]},
        {"title":"missing", "urls":["https://example.org/bad"]},
        {"title":"../../paper", "urls":[]},
    ]}
    result = await tool.handler(data, context())
    validate(result, tool.output_schema)
    assert result["files"] == [str(target/"paper-2.pdf")]
    assert [r["status"] for r in result["results"]] == ["saved", "access_required", "no_public_pdf_url"]
    assert sorted(p.name for p in target.iterdir()) == ["paper-2.pdf", "paper.pdf"]
    assert (target/"paper.pdf").read_bytes() == b"untouched"


async def test_unsafe_directory_does_not_write(tmp_path):
    other = tmp_path / "outside"
    other.mkdir()
    fake = tmp_path / "link"
    fake.symlink_to(other)
    tool = pdf.pdf_download_tool(tmp_path)
    with pytest.raises(ToolCallError, match="approved directory"):
        await tool.handler({"path": str(fake), "documents": []}, context())
    assert not list(other.iterdir())


async def test_cancellation_removes_only_the_uncommitted_batch(tmp_path):
    place = tmp_path/"out"
    place.mkdir()
    (place/"existing.pdf").write_bytes(b"untouched")
    async def fetch(url, stream, ctx, _limit):
        if url.endswith("later.pdf"):
            ctx.cancellation_token.cancel()
        return stream.write(GOOD)
    tool = pdf.pdf_download_tool(tmp_path, fetch=fetch)
    with pytest.raises(asyncio.CancelledError):
        await tool.handler({"path":str(place),"documents":[
            {"title":"new", "urls":["https://example.org/first.pdf"]},
            {"title":"another", "urls":["https://example.org/later.pdf"]},
        ]},context())
    assert [p.name for p in place.iterdir()] == ["existing.pdf"]


def fixture_graph(tool):
    array = tool.output_schema["properties"]["files"]
    ref = {"source":"state","field":"files","pointer":""}
    return GraphSpec.model_validate({
        "dsl_version":"1.0",
        "state_fields":{"files":{"value_schema":array,"update_schema":array,
              "initial":{"literal":[]},"reducer":{"name":"builtin.replace","version":"1.0.0"}}},
        "nodes":[{"id":"download","kind":"tool","capability":{"name":tool.name,"version":tool.version},
                  "input_schema":tool.input_schema,"output_schema":tool.output_schema,
                  "input_bindings":{k:{"source":"input","pointer":"/"+k}
                                    for k in tool.input_schema["properties"]},"depends_on":[],
                  "writes":[{"field":"files","output_pointer":"/files"}]}],
        "outputs":{"files":ref},
    })


async def test_static_batch_graph_approved_and_path_only_above_archive_limit(tmp_path):
    calls = []
    content = GOOD.replace(b"synthetic", b"x"*(MAX_FILE_BYTES+20))
    async def fetch(url, stream, _context, _max):
        calls.append(url)
        if url.endswith("no"):
            raise pdf._Unavailable("access_required")
        return stream.write(content)
    definition = pdf.pdf_download_tool(tmp_path, fetch=fetch)
    resources = ExecutionResources()
    tool = resources.file_tool(definition, root=tmp_path, write=True, external_effects=True)
    target = tmp_path/"papers"
    source = fixture_graph(tool)
    model = FakeModelClient()
    engine = DynamicGraphEngine(config=EngineConfig(runs_dir=tmp_path/"runs"),
                                models=ModelBindings(model, model))
    engine.register_tool(tool)
    policy = ExecutionPolicy(allowed_tools=[pdf.CAPABILITY], allowed_side_effect_tools=[pdf.CAPABILITY])
    base = {"path":str(target),"documents":[{"title":"开放论文","urls":["https://example.org/yes"]},
                                          {"title":"闭源论文","urls":["https://example.org/no"]}]}
    store = TaskStore(tmp_path/"tasks")
    try:
        async with resources.run(engine.list_capabilities()):
            refused = await engine.run_graph(
                goal=GoalSpec(objective="PDF", inputs=base, input_schema=tool.input_schema,
                              output_schema=pdf._object(files=tool.output_schema["properties"]["files"])),
                graph_spec=source, policy=policy, on_run_started=lambda run_id: None,
                tool_approval=lambda **kw: {"approval_id":"a"*32,"node_id":"download","tool":pdf.CAPABILITY,"summary":{"target":str(target)}},
            )
        assert refused.execution_status == "AWAITING_APPROVAL", refused.diagnostics
        assert not calls and not target.exists()
        def approve(**kwargs):
            inputs, approval = resources.approval_input(
                kwargs["tool"], kwargs["read_only"], kwargs["inputs"],
            )
            assert approval["target"] == str(target)
            assert approval["parameter_summary"]["documents"]["items"] == 2
            return ToolDispatch(inputs=inputs)
        async with resources.run(engine.list_capabilities()):
            accepted = await engine.resume(
                run_id=refused.run_id, policy=policy, tool_approval=approve,
            )
        assert accepted.execution_status == "COMPLETED", accepted.diagnostics
        assert len(calls) == 2 and not model.requests
        name = target/"开放论文.pdf"
        assert accepted.outputs["files"] == [str(name)]
        assert name.stat().st_size > MAX_FILE_BYTES and name.read_bytes() == content
        assert list(committed_file_operations(accepted)) == [
            (pdf.CAPABILITY, {"path":str(name),"bytes_written":len(content)}),
        ]
        items = store.snapshot("aabbccdd", "1"*32, accepted)
        item, = items
        assert item["storage"] == "path_only" and item["source_path"] == str(name)
        assert "relative_path" not in item and not list(store.files.iterdir())
        with pytest.raises(OSError, match="no backup"):
            store.read_snapshot("aabbccdd", "1"*32, item)
        manager = TaskManager(SimpleNamespace(), store=store)
        assert str(name) in manager.delivery_lines(items)[0]
        name.unlink()
        assert not manager.delivery_items(items)[0]["available"]
        assert manager.delivery_lines(items) == [f"文件已不在原位置：{name}"]
        await manager.close()
    finally:
        store.close()
