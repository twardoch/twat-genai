# this_file: src/twat_genai/backends/_output.py
"""Bounded media downloads and atomic output files."""

from __future__ import annotations

import base64
import binascii
import os
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, BinaryIO

import httpx
from loguru import logger
from slugify import slugify
from twat.common.files import check_output

from twat_genai.backends import _http
from twat_genai.backends._secrets import compact, is_url, redact
from twat_genai.backends.base import BackendError, MediaRequest

CLI_PROMPT_FILE: ContextVar[str | None] = ContextVar("cli_prompt_file", default=None)
MAX_OUTPUT_BYTES = 4 * 1024**3
# Use the ModelsLab script's browser user agent for result downloads.
RESULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}
SLUG_WORDS = 6
SLUG_CHARS = 64
SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/svg+xml": ".svg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/avif": ".avif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
}


def sniff_mime(data: bytes) -> str | None:
    """Recognise common image and video formats by their first bytes."""
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"GIF8"):
        return "image/gif"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "video/webm"
    if data[4:8] == b"ftyp":
        brands = {b"avif": "image/avif", b"avis": "image/avif", b"qt  ": "video/quicktime"}
        return brands.get(data[8:12], "video/mp4")
    return None


def slug(prompt: str) -> str:
    """Name a file after the first words of the prompt."""
    words = " ".join(prompt.split()[:SLUG_WORDS])
    return slugify(words, max_length=SLUG_CHARS, word_boundary=True) or "generated-media"


def output_path(request: MediaRequest, suffix: str, *, index: int = 1, count: int = 1) -> Path:
    """Choose the path for one output; ``index`` counts from 1.

    An existing directory, or a path without a suffix, is a directory. An explicit file
    name is kept as given, even when its suffix does not match the data.
    """
    target = request.output
    if target is None or target.is_dir() or not target.suffix:
        target = (target or Path.cwd()) / f"{slug(request.prompt)}{suffix}"
    return target.with_stem(f"{target.stem}-{index}") if count > 1 else target


def _local_files(value: object) -> Iterator[Path]:
    """Find existing files even in nested provider options, ignoring URLs and non-path text."""
    if isinstance(value, Mapping):
        value = tuple(value.values())
    if isinstance(value, list | tuple):
        for item in value:
            yield from _local_files(item)
    elif isinstance(value, str | Path) and not is_url(str(value)):
        try:
            path = Path(value).expanduser()
            if path.is_file():
                yield path
        except (OSError, RuntimeError, ValueError):
            return  # Arbitrary text can be too long for a filename or start with an unknown ~user.


def check_existing(target: Path | None, overwrite: bool, request: MediaRequest | None = None) -> None:
    """Check explicit files before submission and generated names before replacement."""
    if target is None or target.is_dir():
        return
    inputs = _local_files((request.images, CLI_PROMPT_FILE.get(), request.params)) if request else ()
    try:
        check_output(target, inputs, overwrite=overwrite)
    except NotADirectoryError as err:
        msg = f"Cannot create output folder {target.parent}: {err}"
        raise BackendError(msg) from err
    except (OSError, ValueError, RuntimeError) as err:
        msg = (
            f"Output and input are the same file: {target}"
            if isinstance(err, ValueError) and target.is_file()
            else str(err)
        )
        raise BackendError(msg) from err


def validate_output(request: MediaRequest) -> None:
    """Validate an explicit target, even on dry runs."""
    check_existing(request.output, request.overwrite, request)


def prepare_output(request: MediaRequest) -> None:
    """Create the output folder up front, so a bad path fails before anything is paid for."""
    folder = output_path(request, ".tmp").parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        msg = f"Cannot create output folder {folder}: {err.strerror or err}"
        raise BackendError(msg) from err
    if not os.access(folder, os.W_OK):
        msg = f"Output folder is not writable: {folder}"
        raise BackendError(msg)


def _claim(target: Path) -> Path:
    """Reserve a free name by creating it. A finished paid result must not fail on a clash."""
    candidate, number = target, 1
    while True:
        # Windows denies access to a folder and creates the target of a dangling link, so look first.
        if not os.path.lexists(candidate):
            try:
                candidate.open("xb").close()
            except FileExistsError:
                pass  # Another process took the name just now.
            else:
                return candidate
        number += 1
        candidate = target.with_stem(f"{target.stem}-{number}")


def _publish(partial: Path, target: Path, *, overwrite: bool) -> Path:
    """Move a finished temporary file into place without replacing anything unasked."""
    partial.chmod(0o644)
    if not overwrite:
        target = _claim(target)
    partial.replace(target)
    return target


def download(
    url: str, stream: BinaryIO, *, limit: int, timeout: float = _http.READ_TIMEOUT, result: bool = False
) -> str:
    """Bound advertised and decoded bytes. HTTPX applies the timeout to each network read."""

    def save(response: httpx.Response) -> str:
        stream.seek(0)
        stream.truncate()
        try:
            length = int(response.headers.get("content-length", "0"))
        except ValueError:
            length = -1
        if length < 0:
            msg = "Invalid Content-Length in download"
            raise BackendError(msg)
        if length > limit:
            msg = f"Download exceeds the {limit} byte limit"
            raise BackendError(msg)
        for chunk in response.iter_bytes():
            if stream.tell() + len(chunk) > limit:
                msg = f"Download exceeds the {limit} byte limit"
                raise BackendError(msg)
            stream.write(chunk)
        return str(response.headers.get("content-type", "")).split(";")[0].strip().lower()

    return _http.read(
        url,
        save,
        headers=RESULT_HEADERS if result else None,
        timeout=timeout,
        include_error_body=False,
        job="result" if result else None,
    )


def _write_item(item: str | bytes | Path, stream: BinaryIO) -> str:
    """Write one result to ``stream`` and return the MIME type its source declared."""
    if isinstance(item, Path):
        with item.open("rb") as source:
            shutil.copyfileobj(source, stream)
        return ""
    if isinstance(item, bytes):
        stream.write(item)
        return ""
    if item.startswith("data:"):
        header, _, encoded = item.partition(",")
        try:
            stream.write(base64.b64decode(encoded, validate=True))
        except binascii.Error as err:
            msg = "The provider returned invalid base64 data"
            raise BackendError(msg) from err
        return header.removeprefix("data:").split(";")[0]

    if not is_url(item):
        msg = "Expected a media URL, data URI, bytes or a local Path"
        raise BackendError(msg)
    return download(item, stream, limit=MAX_OUTPUT_BYTES, result=True)


def _save_one(item: str | bytes | Path, request: MediaRequest, index: int, count: int, *, verify_video: bool) -> Path:
    folder = output_path(request, ".tmp", index=index, count=count).parent
    folder.mkdir(parents=True, exist_ok=True)  # for backends called without the api module
    descriptor, name = tempfile.mkstemp(dir=folder, prefix=".twat-genai-", suffix=".part")
    partial = Path(name)
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            declared = _write_item(item, stream)
            stream.seek(0)
            head = stream.read(16)
        detected = sniff_mime(head)
        if verify_video and (len(head) < 12 or not detected or not detected.startswith("video/")):
            msg = "Expected video in MP4, MOV or WebM format"
            raise BackendError(msg)
        mime = detected or declared
        if not head or (
            mime not in ("", "application/octet-stream", "binary/octet-stream")
            and not mime.startswith(("image/", "video/", "audio/"))
        ):
            msg = f"Expected media, received {mime or 'nothing'}"
            raise BackendError(msg)
        fallback = ".mp4" if request.operation.endswith("v") else ".png"
        target = output_path(request, SUFFIXES.get(mime, fallback), index=index, count=count)
        overwrite = request.overwrite is True and not target.is_dir()
        try:
            if overwrite:
                check_existing(target, overwrite, request)
        except BackendError:
            overwrite = False  # If file identity changed or became unreadable, reserve a fresh name.
        return _publish(partial, target, overwrite=overwrite)
    finally:
        partial.unlink(missing_ok=True)


@dataclass
class Recovery:
    """Keep earlier jobs and intermediate results available during multi-stage generation."""

    job_ids: list[str]
    urls: set[str] = field(default_factory=set)


@contextmanager
def recover(*job_ids: str | None) -> Iterator[Recovery]:
    """Report known jobs and unsaved results without swallowing Ctrl-C."""
    state = Recovery([job_id for job_id in job_ids if job_id])
    try:
        yield state
    except KeyboardInterrupt:
        if state.job_ids:
            logger.warning(redact(f"Interrupted. Fetch with query: {','.join(state.job_ids)}"))
        if state.urls:
            logger.warning(redact(f"Unsaved URLs: {' '.join(sorted(state.urls))}"))
        raise


def save_media(
    items: Sequence[str | bytes | Path],
    request: MediaRequest,
    *,
    job_id: str | None = None,
    raw: Mapping[str, Any] | None = None,
    verify_video: bool = False,
    recovery: Recovery | None = None,
    failures: list[str] | None = None,
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Save URLs, data URIs, local paths or raw bytes, and return ``(files, urls)`` for the result.

    Each file is written under a temporary name and renamed when complete. The items are
    already paid for, so an error lists what was saved and every URL still to fetch.
    """
    if not items:
        msg = f"The provider returned no media{f' for job {job_id}' if job_id else ''}"
        if raw is not None:
            msg += f" — provider answer {compact(raw)}"
        raise BackendError(msg)
    urls = tuple(item for item in items if isinstance(item, str) and is_url(item))
    local = tuple(str(item) for item in items if isinstance(item, Path))
    if local:
        request = replace(request, images=request.images + local)
    files: list[Path] = []
    with nullcontext(recovery) if recovery else recover(job_id) as state:
        state.urls.update(urls)
        for index, item in enumerate(items, start=1):
            try:
                files.append(_save_one(item, request, index, len(items), verify_video=verify_video))
            except (BackendError, OSError) as err:
                facts = [f"Generation finished, but output {index} was not saved: {err}"]
                if failures is not None:
                    if isinstance(item, str) and is_url(item):
                        facts.append(item)
                    failures.append(" ".join(facts))
                    continue
                facts += [f"Job: {job_id}"] if job_id else []
                if raw and raw.get("status"):
                    facts.append(f"Provider: {compact(raw['status'])} {compact(raw.get('message', ''))}".rstrip())
                facts += [f"Saved: {', '.join(map(str, files))}"] if files else []
                facts += [f"URLs: {' '.join(urls)}"] if urls else []
                raise BackendError("\n".join(facts)) from err
            if isinstance(item, str):
                state.urls.discard(item)
    return tuple(files), tuple(redact(url) for url in urls)
