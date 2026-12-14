"""Compact only a verified, deterministic daily-report render artifact."""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import re
import stat

from dynamic_graph.execution.errors import ToolCallError

from ..tools.trending import github_trending_renderer

DAILY_URL = "https://github.com/trending?since=daily"
MAX_HTML_BYTES = 1_048_576


def _read_saved_digest(path, expected_bytes, *, root=Path("/tmp").resolve()):
    """Read only this exact local delivery, without following a replacement symlink."""
    if (
        not Path(path).is_absolute() or Path(path).parent != root
        or not re.fullmatch(r"github-trending-[0-9]{4}-[0-9]{2}-[0-9]{2}\.html", Path(path).name)
        or type(expected_bytes) is not int or not 0 < expected_bytes <= MAX_HTML_BYTES
    ):
        return None
    flags = os.O_RDONLY | os.O_NOFOLLOW
    with _open_fd(root, flags | os.O_DIRECTORY) as directory:
        with _open_fd(Path(path).name, flags | os.O_NONBLOCK, dir_fd=directory) as file:
            before = os.fstat(file)
            if not stat.S_ISREG(before.st_mode) or before.st_size != expected_bytes:
                return None
            checksum = sha256()
            count = 0
            while count <= expected_bytes:
                block = os.read(file, min(64 * 1024, expected_bytes + 1 - count))
                if not block:
                    break
                count += len(block)
                checksum.update(block)
            after = os.fstat(file)
            if count != expected_bytes or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns,
            ):
                return None
            # The pathname must still identify the inode we read.
            link = os.stat(Path(path).name, dir_fd=directory, follow_symlinks=False)
            if (link.st_dev, link.st_ino) != (after.st_dev, after.st_ino):
                return None
            return checksum.hexdigest()


@contextmanager
def _open_fd(path, flags, **kwargs):
    file = os.open(path, flags, **kwargs)
    try:
        yield file
    finally:
        os.close(file)


def _compact_projection(old, html):
    """Keep every exact excerpt, sharing overlapping character windows."""
    preview, tail, excerpts = old["preview"], old["tail"], old["excerpts"]
    if html[:len(preview)] != preview or not html.endswith(tail) or not isinstance(excerpts, list):
        raise ValueError("recorded_html_projection_changed")
    ranges = []
    for entry in excerpts:
        start = max(0, entry["offset"] - 100)
        end = start + len(entry["text"])
        if set(entry) != {"match", "offset", "text"} or html[start:end] != entry["text"]:
            raise ValueError("recorded_html_excerpt_changed")
        ranges.append((start, end))
    sections = [("preview", 0, len(preview)), ("tail", len(html) - len(tail), len(html))]
    merged = []
    for start, end in sorted(ranges):
        if any(a <= start and end <= b for _, a, b in sections):
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    windows = [html[start:end] for start, end in merged]
    sections.extend((f"windows/{i}", start, end) for i, (start, end) in enumerate(merged))
    packed = []
    for entry, (start, end) in zip(excerpts, ranges, strict=True):
        key, offset, _ = next(s for s in sections if s[1] <= start and end <= s[2])
        packed.append({**{k: v for k, v in entry.items() if k != "text"},
                       "text_range": [key, start - offset, end - offset]})
    return {**old, "excerpts": packed, **({"windows": windows} if windows else {})}


async def compact_daily_evidence(goal, graph, evidence, *, read_saved_digest):
    """Return a compact view or None; do not mutate the original evidence."""
    from .evidence import browser_launch_acceptance

    try:
        coverage = evidence["artifact_coverage"]
        if coverage["omitted"] or coverage["unread"]:
            return None
        if browser_launch_acceptance(goal.success_criteria, graph, evidence) is None:
            return None
        nodes = {n["id"]: n for n in graph.document()["nodes"]}
        render, write, verify, fetch = (nodes[key] for key in (
            "build_html", "write_html", "read_html", "fetch_trending",
        ))
        html_ref = {"source": "state", "field": "html_document", "pointer": ""}
        repos_ref = {"source": "state", "field": "trending_data", "pointer": "/repos"}
        if (
            fetch["input_bindings"].get("url") != {"literal": DAILY_URL}
            or render.get("capability") != {"name": "github.render_daily_trending", "version": "1.0.0"}
            or render.get("writes") != [{"field": "html_document", "output_pointer": "/html"}]
            or "build_html" not in write["depends_on"]
            or write["input_bindings"].get("content") != html_ref
            or verify["input_bindings"].get("required_links") != repos_ref
        ):
            return None

        def artifact(node):
            matches = [(i, a["output"]) for i, a in enumerate(evidence["artifacts"])
                       if a.get("source_node") == node]
            if len(matches) != 1:
                raise ValueError("unbound_artifact")
            return matches[0]

        index, recorded = artifact("build_html")
        _, data = artifact("parse_trending")
        _, saved = artifact("read_html")
        day = goal.inputs["workflow_parameters"]["date"]
        timezone = goal.inputs["timezone"]
        repos = data["repos"]
        if (
            data["source_url"] != DAILY_URL
            or not repos or any(not isinstance(repo, dict) or "url" not in repo for repo in repos)
            or saved["links_verified"] != len({repo["url"] for repo in repos})
            or saved["path"] != str(Path("/tmp").resolve() / f"github-trending-{day}.html")
        ):
            return None
        html = (await github_trending_renderer().handler(
            {"date": day, "timezone": timezone, "trending_data": data}, None,
        ))["html"].encode("utf-8")
        if not 0 < len(html) <= MAX_HTML_BYTES or saved["bytes_verified"] != len(html):
            return None
        digest = sha256(html).hexdigest()
        old_html = recorded["html"]
        if isinstance(old_html, dict):
            if old_html.get("sha256") != digest or old_html.get("bytes") != len(html):
                return None
        elif not isinstance(old_html, str) or old_html.encode("utf-8") != html:
            return None
        if await read_saved_digest(saved["path"], len(html)) != digest:
            return None

        compact = deepcopy(evidence)
        if not isinstance(old_html, dict):
            return None
        projected = _compact_projection(old_html, html.decode("utf-8"))
        projected["readback"] = {
            "proof": "daily_render_and_readback_sha256_v1", "path": saved["path"],
            "sha256": digest, "links_verified": saved["links_verified"],
        }
        if len(str(projected).encode()) >= len(str(old_html).encode()):
            return None
        compact["artifacts"][index]["output"]["html"] = projected
        # The final report is already available verbatim in evidence.outputs.
        for record in compact["artifacts"]:
            if record.get("source_node") == "final_report" and record.get("output") == compact["outputs"]:
                record["output"] = {"exact_copy_of": "/evidence/outputs"}
        return compact
    except (AttributeError, KeyError, TypeError, ValueError, OSError, ToolCallError):
        return None
