"""Request the desktop's default browser to open explicitly selected web URLs."""

import asyncio
import os
import sys
import unicodedata
from urllib.parse import urlsplit

import httpx
from dynamic_graph import ToolDefinition
from dynamic_graph.execution.errors import ToolCallError

NAME = "browser.open_urls"
VERSION = "1.0.0"
CAPABILITY = f"{NAME}@{VERSION}"
MAX_URLS = 16
MAX_URL_BYTES = 4096
MAX_BATCH_BYTES = 24 * 1024
LAUNCH_SECONDS = 5
STATUSES = ("requested", "failed", "unconfirmed", "not_requested")

URL_SCHEMA = {"type": "string", "minLength": 1, "maxLength": MAX_URL_BYTES}
LAUNCH_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"url": URL_SCHEMA, "status": {"type": "string", "enum": list(STATUSES)}},
    "required": ["url", "status"],
}
LAUNCHES_SCHEMA = {"type": "array", "items": LAUNCH_SCHEMA}


def validated_urls(value):
    """All inputs are checked before the approval or any desktop launch."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_URLS:
        raise ToolCallError("Expected one to sixteen HTTP(S) URLs", code="BROWSER_URL_INVALID")
    checked = []
    total = 0
    for url in value:
        try:
            if not isinstance(url, str) or not url or "\\" in url or any(
                c.isspace() or unicodedata.category(c).startswith("C") for c in url
            ):
                raise ValueError
            size = len(url.encode("utf-8"))
            total += size
            if size > MAX_URL_BYTES or total > MAX_BATCH_BYTES:
                raise ValueError
            parts = urlsplit(url)
            parsed = httpx.URL(url)
            # Reject every non-web scheme, credentials, ambiguous authority,
            # and malformed port. Do not normalize or rewrite the actual URL.
            if (parts.scheme not in ("http", "https") or not parts.hostname or not parsed.raw_host
                    or parts.username is not None or parts.password is not None or "%" in parts.netloc
                    or parts.port == 0 or parsed.scheme != parts.scheme
                    or url[:len(parts.scheme) + 3].lower() != parts.scheme + "://"):
                raise ValueError
            if url not in checked:
                checked.append(url)
        except (ValueError, UnicodeError, httpx.InvalidURL):
            raise ToolCallError("Invalid HTTP(S) browser URL; no links were opened",
                                code="BROWSER_URL_INVALID") from None
    return checked


async def _launch(url, deadline):
    if sys.platform == "win32":
        # The Windows shell association opens HTTP(S) using the default browser.
        try:
            os.startfile(url)
        except OSError:
            return "failed"
        return "requested"
    command = "/usr/bin/open" if sys.platform == "darwin" else "xdg-open"
    process = None
    try:
        async with asyncio.timeout_at(deadline):
            process = await asyncio.create_subprocess_exec(
                command, url, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            return "requested" if await process.wait() == 0 else "failed"
    except OSError:
        return "failed"
    except (TimeoutError, asyncio.CancelledError) as exc:
        if process is not None and process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
        if isinstance(exc, asyncio.CancelledError):
            raise
        # The request could already have reached the OS. Never retry it.
        return "unconfirmed"


def browser_open_urls_tool():
    async def launch(data, context):
        urls = validated_urls(data["urls"])
        loop = asyncio.get_running_loop()
        receipts = []
        for url in urls:
            if context.cancellation_token.cancelled:
                raise asyncio.CancelledError
            # Leave a little time for the engine to commit partial receipts.
            deadline = min(loop.time() + LAUNCH_SECONDS, context.deadline - 0.25)
            if deadline <= loop.time():
                status = "not_requested"
            else:
                status = await _launch(url, deadline)
            receipts.append({"url": url, "status": status})
        return {"browser_launches": receipts}

    return ToolDefinition(
        NAME, VERSION,
        "Request the local desktop's default browser to open one or more exact HTTP(S) URLs "
        "(HTML, images, PDFs, repositories, or other web resources). Only on an explicit user "
        "request to open/visit links, not on ordinary search or source reading. Bind the exact "
        "URLs selected from the current request or its resolved prior result; 1–16 links, deduplicated in order. "
        "One approval covers the listed URLs. No shell, no login or interaction, no page fetch "
        "or rendering verification. requested means OS launcher accepted the request only; "
        "failed/unconfirmed/not_requested are not successful receipts. Never retry uncertain launches.",
        {"type": "object", "additionalProperties": False, "properties": {
            # The input may be an existing unbounded goal array. Bounds and
            # URL syntax are enforced on the actual batch before approval/launch.
            "urls": {"type": "array", "items": {"type": "string"}},
        }, "required": ["urls"]},
        {"type": "object", "additionalProperties": False, "properties": {
            "browser_launches": LAUNCHES_SCHEMA,
        }, "required": ["browser_launches"]},
        launch, read_only=False, idempotent=False, reentrant=False,
    )
