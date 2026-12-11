"""Conservative admission and deterministic graph for copying a prior reply."""
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from dynamic_graph import GoalSpec, GraphSpec, ToolDefinition
from dynamic_graph.execution.errors import ToolCallError
from dynamic_graph.tools import file_read_text_tool

from ..message import messages

TEXT = {"type": "string"}
FILES = {"type": "array", "items": TEXT}
LIMIT = 131_072
WRITER = "file.write_text"
VERIFY = "file.verify_text_sha256"
VERSION = "1.0.0"

# Parse only the complete, unambiguous operation; never interpret shell syntax.
_TARGET = r"(?P<path>/(?:private/)?tmp(?:/[\w./\-\u3400-\u9fff]+)?)"
_NEAR = re.compile(
    rf"(?:请)?(?:把|将)(?:刚才|上一条|上条|上一轮)(?:的)?(?:回答|答复|回复)(?:原样|逐字)?保存到\s*{_TARGET}"
)
_TOPIC = re.compile(
    rf"(?:请)?(?:把|将)之前(?:“(?P<zh>[^”]+)”|\"(?P<en>[^\"]+)\")的"
    rf"(?:回答|答复|回复)(?:原样|逐字)?保存到\s*{_TARGET}"
)


def _schema(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


WRITE_IN = {**_schema(path=TEXT, content=TEXT),
            "properties": {"path": TEXT, "content": TEXT, "overwrite": {"type": "boolean"}}}
WRITE_OUT = _schema(path=TEXT, bytes_written={"type": "integer", "minimum": 0})
VERIFY_IN = _schema(path=TEXT, sha256=TEXT)
VERIFY_OUT = _schema(answer=TEXT, files=FILES)


@dataclass(frozen=True)
class ExactSave:
    path: str
    body: str


def _topic(text):
    return text.strip().rstrip("？?").rstrip()


def exact_save(text, *, latest=None, prior=()):
    """Return None for any uncertain source, target, or overwrite."""
    near = _NEAR.fullmatch(text.strip())
    named = _TOPIC.fullmatch(text.strip()) if near is None else None
    if near is None and named is None:
        return None
    match = near or named
    requested = Path(match["path"])
    if ".." in requested.parts:
        return None
    if near is not None:
        body = latest
    else:
        topic = _topic(named["zh"] or named["en"])
        if not topic:
            return None
        matches = [candidate for question, candidate in prior if _topic(question) == topic]
        body = matches[0] if len(matches) == 1 else None
        if str(requested) in ("/tmp", "/private/tmp"):
            if not re.fullmatch(r"[\w -]{1,60}", topic):
                return None
            requested /= topic + ".md"
    if not body or requested.suffix.lower() not in {".md", ".txt"}:
        return None
    try:
        if len(body.encode("utf-8")) > LIMIT:
            return None
        target = requested.resolve()
        if (not target.is_relative_to(Path("/tmp").resolve()) or not target.parent.is_dir()
                or requested.is_symlink() or target.exists()):
            return None
    except (OSError, RuntimeError, ValueError):
        return None
    return ExactSave(str(target), body)


def verify_exact_text_tool(root="/tmp"):
    reader = file_read_text_tool(root=root, max_bytes=LIMIT)

    async def verify(data, context):
        saved = await reader.handler({"path": data["path"]}, context)
        if sha256(saved["content"].encode("utf-8")).hexdigest() != data["sha256"]:
            raise ToolCallError("Saved UTF-8 text does not match the expected SHA-256")
        return {"answer": messages.EXACT_REPLY_SAVED, "files": [saved["path"]]}

    return ToolDefinition(
        VERIFY, VERSION, "Verify UTF-8 text against a SHA-256 digest without returning file content.",
        VERIFY_IN, VERIFY_OUT, verify,
    )


def _ref(field):
    return {"source": "state", "field": field, "pointer": ""}


def _input(field):
    return {"source": "input", "pointer": "/" + field}


def _state(schema, initial):
    return {"value_schema": schema, "update_schema": schema, "initial": {"literal": initial},
            "reducer": {"name": "builtin.replace", "version": VERSION}}


def _node(node_id, capability, inputs, outputs, bindings, writes, depends=()):
    return {"id": node_id, "kind": "tool", "capability": {"name": capability, "version": VERSION},
            "input_schema": inputs, "output_schema": outputs, "input_bindings": bindings,
            "writes": [{"field": field, "output_pointer": "/" + field} for field in writes],
            "depends_on": list(depends)}


def build_exact_save(save, request_id):
    goal = GoalSpec(
        request_id=request_id, objective=messages.EXACT_REPLY_SAVE_OBJECTIVE,
        context={"exact_reply_save": True},
        inputs={"path": save.path, "content": save.body,
                "sha256": sha256(save.body.encode("utf-8")).hexdigest()},
        output_schema=VERIFY_OUT,
    )
    graph = GraphSpec.model_validate({
        "dsl_version": "1.0",
        "state_fields": {"path": _state(TEXT, ""), "answer": _state(TEXT, ""), "files": _state(FILES, [])},
        "nodes": [
            _node("write", WRITER, WRITE_IN, WRITE_OUT, {"path": _input("path"), "content": _input("content")}, ("path",)),
            _node("verify", VERIFY, VERIFY_IN, VERIFY_OUT, {"path": _ref("path"), "sha256": _input("sha256")},
                  ("answer", "files"), ("write",)),
        ],
        "outputs": {field: _ref(field) for field in ("answer", "files")},
    })
    return goal, graph
