"""Deliver local reminders through macOS Notification Center."""

import asyncio
import sys
from contextlib import suppress

SCRIPT = """
on run argv
    display notification (item 1 of argv) with title (item 2 of argv) sound name "Glass"
end run
"""


async def notify_desktop(text: str, title: str) -> bool | None:
    if sys.platform != "darwin":
        return None
    try:
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/osascript", "-e", SCRIPT, "--", text, title,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
    except (OSError, ValueError):
        return False
    try:
        return await asyncio.wait_for(process.wait(), timeout=5) == 0
    except (TimeoutError, asyncio.CancelledError):
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        raise
