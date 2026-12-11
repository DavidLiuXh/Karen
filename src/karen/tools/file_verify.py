"""Verify an HTML delivery without exposing its full contents to a model."""

from html.parser import HTMLParser

from dynamic_graph import ToolDefinition
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.tools import file_read_text_tool


class _DocumentLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.boundaries = []
        self.links = set()

    def handle_starttag(self, tag, attrs):
        if tag in {"html", "body"}:
            self.boundaries.append(tag)
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.add(href)

    def handle_endtag(self, tag):
        if tag in {"html", "body"}:
            self.boundaries.append(f"/{tag}")


def file_verify_html_tool(root="/tmp"):
    read = file_read_text_tool(root=root)

    async def verify(data, context):
        saved = await read.handler({"path": data["path"]}, context)
        content = saved["content"]
        byte_count = len(content.encode("utf-8"))
        expected_bytes = data.get("expected_bytes")
        if expected_bytes is not None and byte_count != expected_bytes:
            raise ToolCallError("Saved HTML byte count differs from the write result")
        document = _DocumentLinks()
        document.feed(content)
        document.close()
        if document.boundaries != ["html", "body", "/body", "/html"]:
            raise ToolCallError("Saved HTML is missing document boundaries or has invalid nesting")
        required = {item["url"] for item in data.get("required_links", [])}
        missing = required - document.links
        if missing:
            raise ToolCallError(f"Saved HTML is missing {len(missing)} expected link(s)")
        return {
            "path": saved["path"],
            "bytes_verified": byte_count,
            "links_verified": len(required),
        }

    return ToolDefinition(
        "file.verify_html",
        "1.0.0",
        "Verify a saved UTF-8 HTML document has explicit html/body boundaries, an optional "
        "expected byte count and all optional required anchor URLs. Bind required_links to "
        "a list of text records with a url field. Returns a small verification receipt "
        "instead of page contents. This checks file structure and links, not browser rendering.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "expected_bytes": {"type": "integer", "minimum": 0},
                "required_links": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"url": {"type": "string"}},
                        "required": ["url"],
                        "additionalProperties": {"type": "string"},
                    },
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "bytes_verified": {"type": "integer"},
                "links_verified": {"type": "integer"},
            },
            "required": ["path", "bytes_verified", "links_verified"],
            "additionalProperties": False,
        },
        verify,
        read_only=True,
    )
