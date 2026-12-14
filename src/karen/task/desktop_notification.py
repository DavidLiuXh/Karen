"""Deliver local reminders through macOS Notification Center."""

import asyncio
import os
import sys
from base64 import b64encode
from contextlib import suppress

SCRIPT = """
on run argv
    display notification (item 1 of argv) with title (item 2 of argv) sound name "Glass"
end run
"""


def iterm_turn_sender(stdin, stdout):
    """Use iTerm2's own focus check and click-to-reveal behavior for local sessions."""
    env = os.environ
    if (
        sys.platform != "darwin" or env.get("KAREN_ITERM_TURN_NOTIFICATIONS", "1") != "1"
        or env.get("TERM_PROGRAM") != "iTerm.app" or not env.get("ITERM_SESSION_ID")
        or any(env.get(key) for key in ("TMUX", "STY", "SSH_CONNECTION", "SSH_TTY"))
    ):
        return None
    try:
        fd = stdout.fileno()
        if os.ttyname(stdin.fileno()) != os.ttyname(fd):
            return None
    except (AttributeError, OSError, ValueError):
        return None

    def send(text: str, title: str) -> bool:
        # Base64 prevents content from ever inserting terminal control codes or
        # extra rich-notification fields (e.g. an image path).
        message = b64encode(text.encode("utf-8"))
        heading = b64encode(title.encode("utf-8"))
        terminator = b"\x1b\\"
        payload = b"\x1b]1337;Notification=title=" + heading + b";message=" + message + terminator
        if len(payload) > 1024:
            return False
        try:
            written = os.write(fd, payload)
            if written == len(payload):
                return True
            # Close a possibly incomplete escape sequence before falling back.
            if written:
                os.write(fd, terminator)
        except OSError:
            pass
        return False

    return send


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
