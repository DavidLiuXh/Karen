"""Hold a bounded, per-turn macOS power assertion without waking the display."""

import os
import subprocess
import sys
from contextlib import contextmanager

_MAX_ASSERTION_SECONDS = 900


@contextmanager
def keep_macos_awake(enabled, observer):
    if not enabled or sys.platform != "darwin":
        yield
        return
    try:
        process = subprocess.Popen(
            ["/usr/bin/caffeinate", "-i", "-s", "-t", str(_MAX_ASSERTION_SECONDS),
             "-w", str(os.getpid())],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        observer.emit("task.sleep_guard_unavailable", status="degraded", data={"errno": exc.errno})
        yield
        return
    try:
        yield
    finally:
        code = process.poll()
        if code is None:
            process.terminate()
            try:
                process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        elif code != 0:
            observer.emit("task.sleep_guard_unavailable", status="degraded", data={"exit_code": code})
