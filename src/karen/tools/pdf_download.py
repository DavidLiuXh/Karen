"""Bounded anonymous public PDF downloads to an approved local directory."""

import asyncio
import ipaddress
import os
import re
import socket
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urljoin, urlsplit
from uuid import uuid4

import httpx
from dynamic_graph import ToolDefinition
from dynamic_graph.execution.errors import ToolCallError

NAME = "file.download_public_pdfs"
VERSION = "1.0.0"
CAPABILITY = f"{NAME}@{VERSION}"
MAX_DOCUMENTS = 16
MAX_PDF_BYTES = 16 * 1_048_576
DOCUMENT_SECONDS = 10
CHUNK_BYTES = 64 * 1024
REDIRECTS = {301, 302, 303, 307, 308}
PDF_TYPES = {"application/pdf", "application/octet-stream"}
DIR_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY


class _Unavailable(Exception):
    pass


def _url(value):
    try:
        if not isinstance(value, str) or any(c.isspace() or ord(c) < 32 for c in value):
            raise ValueError
        parts = urlsplit(value)
        if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                or parts.password is not None or parts.port not in (None, 443)):
            raise ValueError
        url = httpx.URL(value)
        if not url.raw_host or len(url.raw_host) > 253:
            raise ValueError
        return url.copy_with(fragment=None)
    except (ValueError, httpx.InvalidURL):
        raise _Unavailable("not_public_https") from None


async def _public_ips(host):
    try:
        records = await asyncio.get_running_loop().getaddrinfo(
            host, 443, family=socket.AF_INET, type=socket.SOCK_STREAM,
        )
        addresses = tuple(dict.fromkeys(str(ipaddress.IPv4Address(rec[4][0])) for rec in records))
    except (OSError, ValueError):
        raise _Unavailable("network_unavailable") from None
    if not addresses:
        raise _Unavailable("network_unavailable")
    # Resolve once, reject non-public resolutions, and connect to these exact
    # addresses. The original hostname still authenticates the TLS certificate.
    for address in addresses:
        ip = ipaddress.ip_address(address)
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise _Unavailable("not_public_https")
    return addresses[:2]


async def _stream_pdf(response, stream, context, max_bytes):
    media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type not in PDF_TYPES or response.headers.get("content-encoding", "identity") != "identity":
        raise _Unavailable("not_pdf")
    try:
        size = int(response.headers.get("content-length", "0"))
    except ValueError:
        raise _Unavailable("invalid_pdf") from None
    if size > max_bytes:
        raise _Unavailable("too_large")
    length = 0
    head = b""
    tail = b""
    async for chunk in response.aiter_raw(chunk_size=CHUNK_BYTES):
        if context.cancellation_token.cancelled:
            raise asyncio.CancelledError
        length += len(chunk)
        if length > max_bytes:
            raise _Unavailable("too_large")
        if len(head) < 8:
            head = (head + chunk)[:8]
            if len(head) == 8 and not re.fullmatch(rb"%PDF-[12]\.\d", head):
                raise _Unavailable("not_pdf")
        tail = (tail + chunk)[-1024:]
        stream.write(chunk)
    if not re.fullmatch(rb"%PDF-[12]\.\d", head) or not tail.rstrip().endswith(b"%%EOF"):
        raise _Unavailable("invalid_pdf")
    if size and length != size:
        raise _Unavailable("invalid_pdf")
    return length


async def _fetch_pdf(value, stream, context, max_bytes):
    url = _url(value)
    # A fresh connection per hop never reuses TLS or cookies across hostnames
    # sharing an IP. No environment proxy, browser session, or credentials.
    for hop in range(4):
        host = url.raw_host.decode("ascii")
        addrs = await _public_ips(host)
        redirect = None
        for address in addrs:
            try:
                async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
                    async with client.stream(
                        "GET", url.copy_with(host=address, port=443),
                        headers={"Host": host, "Accept": "application/pdf",
                                 "Accept-Encoding": "identity", "User-Agent": "Karen-PDF/1.0"},
                        extensions={"sni_hostname": host},
                        timeout=httpx.Timeout(5.0, connect=3.0),
                    ) as response:
                        if response.status_code in REDIRECTS:
                            location = response.headers.get("location")
                            if not location or hop == 3:
                                raise _Unavailable("redirect_unavailable")
                            redirect = _url(urljoin(str(url), location))
                            break
                        if response.status_code in {401, 402, 403, 407}:
                            raise _Unavailable("access_required")
                        if response.status_code != 200:
                            raise _Unavailable(f"http_{response.status_code}")
                        return await _stream_pdf(response, stream, context, max_bytes)
            except (httpx.ConnectError, httpx.ConnectTimeout):
                continue
            except httpx.TransportError:
                raise _Unavailable("network_unavailable") from None
        if redirect is None:
            raise _Unavailable("network_unavailable")
        url = redirect
    raise _Unavailable("redirect_unavailable")


@contextmanager
def _directory(root, path):
    target = Path(path)
    try:
        parts = target.relative_to(root).parts
        if not parts or ".." in parts:
            raise ValueError
    except (TypeError, ValueError):
        raise ToolCallError("Download directory must be under the configured home directory") from None
    fd = os.open(root, DIR_FLAGS)
    try:
        for part in parts:
            try:
                os.mkdir(part, 0o700, dir_fd=fd)
            except FileExistsError:
                pass
            child = os.open(part, DIR_FLAGS, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def _stem(title):
    value = unicodedata.normalize("NFKC", title)
    readable = "".join(c if c.isalnum() or c in "-_. " else "_" for c in value)
    return readable.encode()[:120].decode(errors="ignore").strip(" ._") or "paper"


def _publish(fd, temp, title, published):
    base = _stem(title)
    for n in range(1, 101):
        name = f"{base}{'' if n == 1 else '-' + str(n)}.pdf"
        try:
            os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        except FileExistsError:
            continue
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        published.append((name, info.st_ino, info.st_dev))
        return name
    raise _Unavailable("name_conflict")


def _remove_uncommitted(fd, published):
    for name, ino, dev in published:
        try:
            current = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if (current.st_ino, current.st_dev) == (ino, dev):
                os.unlink(name, dir_fd=fd)
        except OSError:
            continue


def _object(**fields):
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def _array(items, limit):
    return {"type": "array", "items": items, "maxItems": limit}


TEXT = {"type": "string"}
DOCS = _array(_object(title={"type": "string", "minLength": 1, "maxLength": 240},
                      urls=_array({"type": "string", "minLength": 1, "maxLength": 3072}, 2)), MAX_DOCUMENTS)
INPUT = _object(path=TEXT, documents={**DOCS, "minItems": 1})
OUTPUT = _object(
    files=_array(TEXT, MAX_DOCUMENTS),
    written=_array(_object(path=TEXT, bytes_written={"type": "integer", "minimum": 1}), MAX_DOCUMENTS),
    results=_array(_object(title=TEXT, status=TEXT), MAX_DOCUMENTS),
)


def pdf_download_tool(root=None, *, fetch=None, max_bytes=MAX_PDF_BYTES):
    root = Path(root if root is not None else Path.home()).resolve(strict=True)
    fetch = fetch or _fetch_pdf

    async def download(data, context):
        path = data["path"]
        written, rows, published = [], [], []
        try:
            with _directory(root, path) as fd:
                try:
                    for item in data["documents"]:
                        if context.cancellation_token.cancelled:
                            raise asyncio.CancelledError
                        status = "no_public_pdf_url"
                        remaining = min(DOCUMENT_SECONDS, context.deadline - time.monotonic() - 1)
                        if remaining <= 0:
                            rows.append({"title": item["title"], "status": "batch_deadline"})
                            continue
                        try:
                            async with asyncio.timeout(remaining):
                                for url in dict.fromkeys(item["urls"]):
                                    temp = ".karen-" + uuid4().hex
                                    file_fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                                                      | os.O_NOFOLLOW, 0o600, dir_fd=fd)
                                    try:
                                        with os.fdopen(file_fd, "wb") as stream:
                                            count = await fetch(url, stream, context, max_bytes)
                                            if context.cancellation_token.cancelled:
                                                raise asyncio.CancelledError
                                            stream.flush()
                                            os.fsync(stream.fileno())
                                        name = _publish(fd, temp, item["title"], published)
                                        written.append({"path": str(Path(path) / name), "bytes_written": count})
                                        status = "saved"
                                        break
                                    except _Unavailable as fault:
                                        status = str(fault)
                                    finally:
                                        os.unlink(temp, dir_fd=fd)
                        except TimeoutError:
                            status = "timeout"
                        rows.append({"title": item["title"], "status": status})
                    if context.cancellation_token.cancelled:
                        raise asyncio.CancelledError
                except BaseException:
                    _remove_uncommitted(fd, published)
                    raise
        except OSError:
            raise ToolCallError("Cannot save PDFs in the approved directory", code="PDF_PATH_UNAVAILABLE") from None
        return {"files": [item["path"] for item in written], "written": written, "results": rows}

    return ToolDefinition(
        NAME, VERSION,
        "Save individual public PDFs to one approved absolute directory under the local home. "
        f"Use {root / 'Downloads' / 'Karen'} if the user did not specify a directory. "
        "Supply identified paper titles and up to two credible public HTTPS PDF candidates per paper "
        "(empty list if unknown); no cookies, passwords or paywall bypass. "
        f"Up to {MAX_DOCUMENTS} documents; {MAX_PDF_BYTES // 1_048_576} MiB each. "
        "No overwrite. Returns actual files, write receipts, and per-paper status. "
        "Only files are deliverable; failures are not files.",
        INPUT, OUTPUT, download, read_only=False, idempotent=False,
    )
