"""Recognize explicitly labeled task references in user input."""

import re
from unicodedata import normalize


def task_reference_ids(text: str) -> set[str]:
    # A bare short hash in a path or quoted result is not a task reference.
    return set(re.findall(
        r"(?:\btask(?:\s*id)?|任务(?:\s*(?:id|编号))?)"
        r"\s*(?:为|是|is\b|[:=])?\s*[`#]*\s*([a-f0-9]{8})(?![a-z0-9_])",
        normalize("NFKC", text).casefold(),
    ))
