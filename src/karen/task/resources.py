"""Run-scoped file leases for the explicitly registered local tools."""

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from dynamic_graph.execution.errors import ToolCallError

from ..observability import Observer
from ..tools.pdf_download import CAPABILITY as PDF_DOWNLOAD_CAPABILITY, MAX_DOCUMENTS
from ..tools.browser import CAPABILITY as BROWSER_OPEN_CAPABILITY, validated_urls


class ExecutionResources:
    def __init__(self, observer=None):
        self.observer = observer or Observer()
        self._current = ContextVar("execution_resource_owner", default=None)
        self._changed = asyncio.Condition()
        self._runs = {}
        self._owners = {}
        self._waiting = {}
        self._calls = {}
        self._file_roots = {}
        self._external_effects = set()
        self._independent_reads = set()
        self._independent_effects = {}
        self._temporary_root = Path("/tmp").resolve(strict=True)

    @staticmethod
    def _file_target(root, data):
        try:
            target = (root / data["path"]).resolve()
            if not target.is_relative_to(root) or target == root:
                raise ValueError
        except (KeyError, ValueError, TypeError, OSError, RuntimeError):
            raise ToolCallError("RESOURCE_PATH_INVALID") from None
        return target

    def approval_input(self, tool, read_only, inputs):
        """Describe protected calls using the same path boundary as file leases."""
        if tool == BROWSER_OPEN_CAPABILITY:
            urls = validated_urls(inputs.get("urls"))
            # Approval displays the actual targets, rather than just the item
            # count. The existing bound dispatch hashes both input variants.
            return {"urls": urls}, {"target": "default browser", "parameter_summary": {"urls": urls}}
        target = None
        root = self._file_roots.get(tool)
        if root is not None:
            target = self._file_target(root, inputs)
            inputs = {**inputs, "path": str(target)}
            if tool not in self._external_effects and target.is_relative_to(self._temporary_root):
                return inputs, None
        elif read_only and tool in self._independent_reads:
            return inputs, None

        summary = {}
        for key, value in inputs.items():
            if key == "path" and target is not None:
                continue
            if tool == PDF_DOWNLOAD_CAPABILITY and key == "documents" and isinstance(value, list):
                summary[key] = {
                    "items": len(value),
                    "titles": [item["title"][:100] for item in value[:MAX_DOCUMENTS]
                               if isinstance(item, dict) and isinstance(item.get("title"), str)],
                }
                continue
            if tool == "git.clone@1.0.0" and key == "url":
                try:
                    url = urlsplit(value)
                    if (
                        url.scheme == "https" and url.hostname and url.username is None
                        and url.password is None and not url.query and not url.fragment
                        and all(c.isprintable() and not c.isspace() for c in value)
                    ):
                        summary[key] = f"https://{url.netloc}{url.path}"
                except ValueError:
                    pass
            if key in summary:
                continue
            if isinstance(value, str):
                summary[key] = {"bytes": len(value.encode("utf-8", errors="replace"))}
            elif isinstance(value, (dict, list)):
                summary[key] = {"items": len(value)}
            else:
                summary[key] = value
        return inputs, {
            "target": str(target) if target is not None else None,
            "parameter_summary": summary,
        }

    @asynccontextmanager
    async def run(self, capabilities):
        owner = uuid4().hex
        managed = self._file_roots.keys() | self._independent_reads | self._independent_effects.keys()
        exclusive = any(
            c.kind in {"tool", "check"} and f"{c.name}@{c.version}" not in managed
            for c in capabilities
        )
        async with self._changed:
            while self._runs and (exclusive or any(self._runs.values())):
                await self._changed.wait()
            self._runs[owner] = exclusive
        context = self._current.set(owner)
        self.observer.emit("execution.resources", data={"owner": owner, "exclusive": exclusive})
        try:
            yield
        finally:
            async with self._changed:
                for path in list(self._owners):
                    self._owners[path].pop(owner, None)
                    if not self._owners[path]:
                        del self._owners[path]
                        self._calls.pop(path, None)
                self._runs.pop(owner)
                self._changed.notify_all()
            self._current.reset(context)

    def _cycle(self, owner, blockers):
        pending, seen = list(blockers), set()
        while pending:
            other = pending.pop()
            if other == owner:
                return True
            if other in seen:
                continue
            seen.add(other)
            for (waiter, _), dependencies in self._waiting.items():
                if waiter == other:
                    pending.extend(dependencies)
        return False

    async def _acquire(self, owner, path, write, context):
        key = (owner, object())
        async with self._changed:
            try:
                while True:
                    holders = self._owners.get(path, {})
                    blockers = {
                        other
                        for other, writing in holders.items()
                        if other != owner and (write or writing)
                    }
                    if not blockers:
                        self._owners.setdefault(path, {})[owner] = write or holders.get(
                            owner, False
                        )
                        return
                    if self._cycle(owner, blockers):
                        raise ToolCallError("RESOURCE_WAIT_CYCLE")
                    self._waiting[key] = blockers
                    self.observer.emit(
                        "execution.resource_wait",
                        data={
                            "run_id": context.run_id,
                            "node_id": context.node_id,
                            "resource": path,
                            "write": write,
                        },
                    )
                    await self._changed.wait()
            finally:
                self._waiting.pop(key, None)

    def independent_read(self, definition):
        """Declare an audited remote read that does not touch tracked local files."""
        if not definition.read_only:
            raise ValueError("Independent reads must be read-only")
        self._independent_reads.add(f"{definition.name}@{definition.version}")
        return definition

    def independent_effect(self, definition):
        """Serialize an audited non-file effect without serializing all runs."""
        if definition.read_only or definition.idempotent:
            raise ValueError("Independent effects must be non-idempotent side effects")
        key = f"{definition.name}@{definition.version}"
        lock = self._independent_effects.setdefault(key, asyncio.Lock())
        original = definition.handler

        async def guarded(data, context):
            if self._current.get() is None:
                raise ToolCallError("RESOURCE_CONTEXT_REQUIRED")
            async with lock:
                if context.cancellation_token.cancelled:
                    raise asyncio.CancelledError
                return await original(data, context)

        # Not an independent read: the usual approval hook remains mandatory.
        return replace(definition, handler=guarded, reentrant=False)

    def file_tool(self, definition, *, root="/tmp", write=False, external_effects=False):
        """Wrap a known path-based handler; do not infer effects from model output."""
        root = Path(root).resolve(strict=True)
        original = definition.handler
        key = f"{definition.name}@{definition.version}"
        self._file_roots[key] = root
        if external_effects:
            self._external_effects.add(key)

        async def guarded(data, context):
            owner = self._current.get()
            if owner is None:
                raise ToolCallError("RESOURCE_CONTEXT_REQUIRED")
            path = str(self._file_target(root, data))
            bound_dispatch = getattr(context, "bound_dispatch", False)
            if bound_dispatch and path != data["path"]:
                raise ToolCallError("RESOURCE_PATH_CHANGED")
            await self._acquire(owner, path, write, context)
            lock = self._calls.setdefault(path, asyncio.Lock())
            async with lock:
                if context.cancellation_token.cancelled:
                    raise asyncio.CancelledError

                # Pass the canonical path checked by the coordinator to the real tool.
                async def invoke():
                    bound_data = {**data, "path": path}
                    if bound_dispatch and str(self._file_target(root, bound_data)) != path:
                        raise ToolCallError("RESOURCE_PATH_CHANGED")
                    return await original(bound_data, context)

                work = asyncio.create_task(invoke())
                try:
                    return await asyncio.shield(work)
                except asyncio.CancelledError:
                    # A file/snapshot thread may still be writing. Keep its lease
                    # until the issued handler has actually stopped.
                    await asyncio.gather(work, return_exceptions=True)
                    raise

        # Per-file call serialization replaces the tool-wide registry mutex.
        return replace(definition, handler=guarded, reentrant=True)
