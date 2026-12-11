import time
from types import SimpleNamespace

import pytest
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.graph.schemas import compatible, validate_value

from karen.tools.file_verify import file_verify_html_tool


@pytest.fixture
def call_context():
    return SimpleNamespace(
        cancellation_token=SimpleNamespace(cancelled=False),
        deadline=time.monotonic() + 5,
    )


@pytest.mark.asyncio
async def test_verify_html_returns_small_receipt_and_accepts_source_records(tmp_path, call_context):
    url = "https://example.com/?a=1&b=2"
    html = '<html><body><a href="https://example.com/?a=1&amp;b=2">入口</a></body></html>'
    target = tmp_path / "report.html"
    target.write_text(html, encoding="utf-8")
    tool = file_verify_html_tool(root=tmp_path)
    records = [{"url": url, "title": "source record"}, {"url": url}]
    props = tool.input_schema["properties"]
    source = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {"url": {"type": "string"}, "title": {"type": "string"}},
            "required": ["url", "title"],
            "additionalProperties": False,
        },
    }
    assert compatible(source, props["required_links"])
    inputs = {"path": str(target), "required_links": records, "expected_bytes": len(html.encode())}
    validate_value(tool.input_schema, inputs)
    receipt = await tool.handler(inputs, call_context)
    validate_value(tool.output_schema, receipt)
    assert receipt == {"path": str(target), "bytes_verified": len(html.encode()), "links_verified": 1}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("html", "extra", "error"),
    [
        ("<html><body>missing closing tag</body>", {}, "missing document boundaries"),
        ("<html><body><script>'<a href=\"https://example.com/\">'</script></body></html>",
         {"required_links": [{"url": "https://example.com/"}]}, "1 expected link"),
        ("<html><body>changed</body></html>", {"expected_bytes": 80}, "byte count"),
    ],
)
async def test_verify_html_fails_incomplete_delivery(tmp_path, call_context, html, extra, error):
    target = tmp_path / "report.html"
    target.write_text(html, encoding="utf-8")
    tool = file_verify_html_tool(root=tmp_path)
    with pytest.raises(ToolCallError, match=error):
        await tool.handler({"path": str(target), **extra}, call_context)
