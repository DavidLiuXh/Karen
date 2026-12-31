"""User-facing execution results shared by terminal and messaging channels."""

import json
import re
from pathlib import Path

from dynamic_graph import RunResult
from dynamic_graph.execution.errors import ToolCallError
from markdown_it import MarkdownIt

from ..message import messages
from .limitation_presentation import hidden_limitation_indices
from ..tools.pdf_download import CAPABILITY as PDF_DOWNLOAD_CAPABILITY, MAX_DOCUMENTS
from ..tools.browser import CAPABILITY as BROWSER_OPEN_CAPABILITY, MAX_URLS, STATUSES, validated_urls

# Inline numbered prose starts at a line boundary or after a colon. Later
# entries follow a semicolon. Preserve code spans and fenced blocks.
_INLINE_ITEM = re.compile(
    r"`+[^`\n]*`+|(?P<lead>^|[：:；;])[ \t]*(?P<number>[1-9][0-9]*)[）)]",
    re.MULTILINE,
)
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")


# Keep the date and clock in one terminal wrapping unit. Separate the unit
# from adjacent prose and timezone labels, including in unspaced CJK text.
_TIMESTAMP = re.compile(
    r"`+[^`\n]*`+|(?<![0-9A-Za-z_/-])(?P<date>\d{4}-\d{2}-\d{2})"
    r"[ \t]+(?P<clock>[0-2]\d:[0-5]\d(?::[0-5]\d)?)(?![\d:])"
)


def _format_numbered_paragraph(text: str) -> str:
    breaks, items = [], []
    for match in _INLINE_ITEM.finditer(text):
        lead, number = match["lead"], match["number"]
        if number == "1" and lead in {"", "：", ":"}:
            items = [match]
        elif items and lead in {"；", ";"} and number == str(len(items) + 1):
            items.append(match)
            if len(items) == 2 and items[0]["lead"]:
                breaks.append(items[0])
            breaks.append(match)
    for match in reversed(breaks):
        text = text[:match.end("lead")] + "\n\n" + text[match.start("number"):]
    return text


def _terminal_timestamp(match: re.Match) -> str:
    if match["date"] is None:
        return match[0]
    start, end = match.span()
    prefix = " " if start and match.string[start - 1].isalnum() else ""
    suffix = " " if match.string[end:end + 1] in {"(", "（"} else ""
    return f"{prefix}{match['date']}T{match['clock']}{suffix}"


def terminal_markdown(text: str) -> str:
    return _format_inline_items(text, markdown_lists=True)


def _format_inline_items(text: str, *, markdown_lists=False) -> str:
    sections, paragraph = [], []
    fence = ""

    def render_paragraph():
        result = _format_numbered_paragraph("".join(paragraph))
        if markdown_lists:
            result = _TIMESTAMP.sub(_terminal_timestamp, result)
            result = re.sub(r"(?m)^( {0,3})([1-9][0-9]*)）[ \t]*", r"\1\2. ", result)
        return result

    for line in text.splitlines(keepends=True):
        marker = _FENCE.match(line)
        if not (fence or marker) and line.strip() and not line.startswith(("    ", "\t")):
            paragraph.append(line)
            continue
        sections.append(render_paragraph())
        paragraph.clear()
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token.startswith(fence) and not line[marker.end():].strip():
                fence = ""
        sections.append(line)
    sections.append(render_paragraph())
    return "".join(sections)


def _diagnostic_message(diagnostic) -> str:
    if diagnostic.code == "MODEL_TIMEOUT" and diagnostic.phase == "planning":
        return messages.PLANNER_MODEL_TIMEOUT
    if diagnostic.code == "MODEL_INPUT_TOO_LARGE":
        return messages.MODEL_INPUT_TOO_LARGE
    if diagnostic.code != "TOOL_FAILED":
        return diagnostic.message
    reason = diagnostic.details.get("reason_code")
    if reason == "TOOL_TRANSPORT_FAILED":
        return messages.TOOL_TRANSPORT_FAILED
    if reason == "TOOL_RESPONSE_INVALID":
        return messages.TOOL_RESPONSE_INVALID
    status = diagnostic.details.get("http_status")
    if reason == "TOOL_HTTP_ERROR" and type(status) is int and 100 <= status <= 599:
        if status in {401, 403}:
            return messages.TOOL_UNAUTHORIZED.format(status=status)
        if status == 429:
            return messages.TOOL_RATE_LIMITED
        if status >= 500:
            return messages.TOOL_UNAVAILABLE.format(status=status)
        return messages.TOOL_HTTP_FAILED.format(status=status)
    return diagnostic.message


def _committed_operation_records(result: RunResult):
    recording = result.recording or {}
    if recording.get("status") != "complete" or not isinstance(recording.get("path"), str):
        return
    root = Path(recording["path"]) / "artifacts"
    for artifact in result.artifacts:
        if artifact.get("commit_state") != "committed" or not isinstance(artifact.get("path"), str):
            continue
        path = Path(artifact["path"])
        try:
            if (path.parent != root or path.suffix != ".json" or path.is_symlink()
                    or root.resolve() != root.absolute() or not path.is_file()):
                continue
            with path.open("rb") as stream:
                raw = stream.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024:
                continue
            record = json.loads(raw)
            if record["source_node"] != artifact.get("node_id"):
                continue
            yield record["capability"], record["output"]
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            continue


def committed_file_operations(result: RunResult):
    for capability, output in _committed_operation_records(result):
        try:
            if capability == PDF_DOWNLOAD_CAPABILITY:
                if not isinstance(output, dict):
                    continue
                paths, writes = output.get("files"), output.get("written")
                if not isinstance(paths, list) or not isinstance(writes, list) or len(writes) > MAX_DOCUMENTS:
                    continue
                if not all(isinstance(item, dict) and isinstance(item.get("path"), str)
                           and item["path"] and not any(ord(c) < 32 for c in item["path"])
                           and type(item.get("bytes_written")) is int and item["bytes_written"] > 0
                           for item in writes):
                    continue
                if paths != [item["path"] for item in writes] or len(paths) != len(set(paths)):
                    continue
                for item in writes:
                    yield PDF_DOWNLOAD_CAPABILITY, item
                continue
            target = output["path"]
            if not isinstance(target, str) or not target or any(ord(c) < 32 for c in target):
                continue
            yield capability, output
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            continue


FILE_WRITE_CAPABILITIES = {"file.write_text@1.0.0", "file.edit_text@1.0.0"}


def _browser_receipt_lines(value):
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_URLS:
        return None
    if not all(isinstance(row, dict) and set(row) == {"url", "status"}
               and isinstance(row["url"], str) and row["status"] in STATUSES for row in value):
        return None
    try:
        if validated_urls([row["url"] for row in value]) != [row["url"] for row in value]:
            return None
    except ToolCallError:
        return None
    labels = {
        "requested": lambda url: messages.PARTIAL_BROWSER_REQUESTED.format(path=url),
        "failed": lambda url: messages.BROWSER_LAUNCH_FAILED.format(url=url),
        "unconfirmed": lambda url: messages.BROWSER_LAUNCH_UNCONFIRMED.format(url=url),
        "not_requested": lambda url: messages.BROWSER_LAUNCH_NOT_REQUESTED.format(url=url),
    }
    lines = [labels[row["status"]](row["url"]) for row in value]
    if any(row["status"] == "requested" for row in value):
        lines.append(messages.BROWSER_LAUNCH_LIMITATION)
    return lines


def _completed_file_operations(result: RunResult) -> list[str]:
    operations = []
    paths = result.outputs.get("files")
    declared = {path for path in paths if isinstance(path, str)} if isinstance(paths, list) else None
    for capability, output in committed_file_operations(result):
        if (capability in FILE_WRITE_CAPABILITIES or capability == PDF_DOWNLOAD_CAPABILITY
                ) and type(output.get("bytes_written")) is int:
            if declared is None or output["path"] in declared:
                operations.append(messages.PARTIAL_FILE_WRITTEN.format(path=output["path"]))
        elif capability == "browser.open_local_page@1.0.0" and output.get("launch_requested") is True:
            operations.append(messages.PARTIAL_BROWSER_REQUESTED.format(path=output["path"]))
    for capability, output in _committed_operation_records(result):
        if capability == BROWSER_OPEN_CAPABILITY and isinstance(output, dict):
            receipts = _browser_receipt_lines(output.get("browser_launches"))
            if receipts:
                operations.extend(receipts)
    return list(dict.fromkeys(operations))


def _limitation_texts(value) -> list[str] | None:
    if not isinstance(value, list):
        return None
    if all(isinstance(item, str) for item in value):
        return value
    # Read existing results without modifying stored outputs or their graph schema.
    if all(isinstance(item, dict) and isinstance(item.get("description"), str) for item in value):
        return [item["description"] for item in value]
    return None


_CITATION_NUMBER = re.compile(r"\[([1-9][0-9]{0,7})\]")
_PUBLIC_REFERENCE = re.compile(r"https?://[^/\s<>\x00-\x1f]+[^\s<>\x00-\x1f]*", re.IGNORECASE)


def _compact_source_references(answer: str, evidence: list[dict]) -> list[str] | None:
    # Only shorten an unambiguous numbered source index. Leave custom source
    # data, missing/mixed numbering, partial results, and explicit prose intact.
    if not evidence or any(
        set(item) != {"source", "text"} or not isinstance(item["text"], str)
        or not isinstance(item["source"], str) or not _PUBLIC_REFERENCE.fullmatch(item["source"])
        for item in evidence
    ):
        return None
    numbers = set()
    for block in MarkdownIt().parse(answer):
        inside_link = False
        for token in block.children or ():
            if token.type == "link_open":
                inside_link = True
            elif token.type == "link_close":
                inside_link = False
            elif token.type == "text" and not inside_link:
                numbers.update(int(n) for n in _CITATION_NUMBER.findall(token.content))
    if numbers != set(range(1, len(evidence) + 1)):
        return None
    references = {}
    for number, item in enumerate(evidence, start=1):
        references.setdefault(item["source"], []).append(f"[{number}]")
    return [
        messages.SOURCE_REFERENCE_ITEM.format(references="".join(labels), source=url)
        for url, labels in references.items()
    ]


def result_display_options(goal):
    context = goal.context if goal is not None else {}
    return {
        "delivery_scope": context.get("delivery_scope", "standard"),
        "full_limitations": context.get("full_limitation_delivery") is True,
    }


def format_result(result: RunResult, *, delivery_scope: str = "standard", full_limitations=False) -> str:
    lines = []
    if result.execution_status == "FAILED":
        completed = _completed_file_operations(result)
        lines.extend([messages.TASK_PARTIAL_FAILURE, *completed] if completed else [messages.TASK_FAILED])
    elif result.execution_status == "CANCELLED":
        lines.append(messages.TASK_CANCELLED)
    elif not result.output_complete:
        lines.append(messages.TASK_INCOMPLETE)

    answer = result.outputs.get("answer")
    has_answer = isinstance(answer, str) and bool(answer.strip())
    if has_answer:
        if lines:
            lines.append(messages.PARTIAL_ANSWER)
        lines.append(_format_inline_items(answer))
    for name, value in result.outputs.items():
        if has_answer and name == "answer":
            continue
        if name == "browser_launches":
            # A model-authored state field is not proof of a side effect.
            # Only show launch receipts from committed browser tool artifacts.
            committed = []
            for capability, output in _committed_operation_records(result):
                if capability == BROWSER_OPEN_CAPABILITY and isinstance(output, dict):
                    actual = output.get("browser_launches")
                    if _browser_receipt_lines(actual) is not None:
                        committed.extend(actual)
            if committed:
                for row in committed:
                    receipt = _browser_receipt_lines([row]) or []
                    lines.extend(line for line in receipt
                                 if line != messages.BROWSER_LAUNCH_LIMITATION and line not in lines)
                if (any(row["status"] == "requested" for row in committed)
                        and messages.BROWSER_LAUNCH_LIMITATION not in lines):
                    lines.append(messages.BROWSER_LAUNCH_LIMITATION)
            if committed != value:
                lines.append(messages.BROWSER_LAUNCH_RECEIPT_UNVERIFIED)
            continue
        if name in {"evidence", "limitations"} and value == []:
            continue
        if (
            name == "evidence"
            and isinstance(value, list)
            and all(
                isinstance(item, dict) and "source" in item and "text" in item for item in value
            )
        ):
            if has_answer and result.execution_status == "COMPLETED" and result.output_complete:
                references = _compact_source_references(answer, value)
                if references is not None:
                    lines.extend([messages.SOURCES_LABEL, *references])
                    continue
            if (delivery_scope == "lookup" and has_answer
                    and result.execution_status == "COMPLETED" and result.output_complete
                    and not _CITATION_NUMBER.search(answer)
                    and all(set(item) == {"source", "text"}
                            and isinstance(item["source"], str)
                            and _PUBLIC_REFERENCE.fullmatch(item["source"])
                            and isinstance(item["text"], str) for item in value)):
                # Preserve full evidence in RunResult/recording, but don't turn a
                # simple resource list into a second answer with repeated excerpts.
                links = list(dict.fromkeys(item["source"] for item in value if item["source"] not in answer))
                if links:
                    lines.extend([messages.SOURCES_LABEL, *(f"- {url}" for url in links)])
                continue
            sources = [
                item for item in value
                if not has_answer or (
                    isinstance(item["source"], str)
                    and item["source"].lower().startswith(("https://", "http://"))
                    and item["source"] not in answer
                )
            ]
            if sources:
                lines.append(messages.SOURCES_LABEL)
                lines.extend(messages.SOURCE_ITEM.format(source=item["source"], text=item["text"])
                             for item in sources)
        elif (
            name == "limitations"
            and (limitations := _limitation_texts(value)) is not None
        ):
            internal = set() if full_limitations else hidden_limitation_indices(result)
            descriptions = [
                text for index, text in enumerate(limitations)
                if index not in internal and (not has_answer or (
                    text.strip()
                    and text not in answer
                    and (full_limitations or not re.fullmatch(r"[A-Z][A-Z0-9_]*", text.strip()))
                ))
            ]
            if descriptions:
                lines.append(messages.LIMITATIONS_LABEL)
                lines.extend(messages.LIMITATION_ITEM.format(description=text)
                             for text in dict.fromkeys(descriptions))
        else:
            if has_answer and name in {"evidence", "limitations"}:
                continue
            text = (
                value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
            )
            lines.append(messages.NAMED_OUTPUT.format(name=name, text=text))
    if not result.outputs and not lines:
        lines.append(messages.EMPTY_RESULT)
    unsuccessful = result.execution_status != "COMPLETED" or not result.output_complete
    for diagnostic in result.diagnostics:
        # Full diagnostics remain on RunResult and in observation records. Routine
        # graph advice and recovered errors do not belong in the delivered answer.
        actionable = diagnostic.action != "NONE"
        if not actionable and not (unsuccessful and diagnostic.severity == "error"):
            continue
        label = messages.WARNING_LABEL if diagnostic.severity == "warning" else messages.DIAGNOSTIC_LABEL
        lines.append(messages.DIAGNOSTIC_ITEM.format(label=label, code=diagnostic.code, message=_diagnostic_message(diagnostic)))
    return "\n\n".join(lines)


def format_task_event(event, *, json_output=False):
    if event.state == "waiting_approval":
        approval = event.approval
        summary = json.dumps(approval["summary"], ensure_ascii=False, indent=2)
        return messages.TASK_APPROVAL_REQUEST.format(
            task_id=event.task_id, tool=approval["tool"], approval_id=approval["approval_id"],
            summary="\n".join(f"    {line}" for line in summary.split("\n")),
        )
    if event.state == "interrupted":
        if event.error == "RESUME_SIDE_EFFECT_UNCERTAIN":
            return messages.TASK_RESUME_UNCERTAIN.format(node_id=event.blocked_node, task_id=event.task_id)
        if event.error:
            return messages.TASK_RESUME_BLOCKED.format(code=event.error)
        return messages.TASK_INTERRUPTED
    if event.error == "TASK_RESULT_NOT_SAVED":
        result = event.turn.result if event.turn is not None else None
        if result is not None:
            return "\n".join((
                messages.TASK_RESULT_NOT_SAVED,
                messages.TASK_RESULT_RUN_REFERENCE.format(run_id=result.run_id),
                format_result(result, **result_display_options(event.turn.session.goal)),
            ))
        return messages.TASK_RESULT_NOT_SAVED
    if event.state == "cancelled" and (event.turn is None or event.turn.result is None):
        return messages.TASK_CANCELLED
    if event.error:
        return messages.TASK_ERROR.format(code=event.error)
    turn = event.turn
    if turn is None:
        return messages.TASK_ERROR.format(code="NO_RESULT")
    if turn.result is not None:
        goal = getattr(turn.session, "goal", None)
        return turn.result.model_dump_json(indent=2) if json_output else format_result(
            turn.result, **result_display_options(goal),
        )
    if turn.response is not None:
        return turn.response if json_output else _format_inline_items(turn.response)
    return "\n".join(turn.session.questions)
