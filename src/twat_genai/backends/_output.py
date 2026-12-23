# this_file: src/twat_genai/backends/_output.py
"""Bounded media downloads and atomic output files."""

from __future__ import annotations

import base64
import binascii
import os
import shutil
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, BinaryIO

import httpx
from slugify import slugify

from twat_genai.backends import _http
from twat_genai.backends._secrets import compact
from twat_genai.backends.base import BackendError, MediaRequest

MAX_OUTPUT_BYTES = 4 * 1024**3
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


def is_url(source: str) -> bool:
    """Tell http(s) URLs from local paths."""
    return source.lower().startswith(("http://", "https://"))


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


def check_existing(target: Path | None, overwrite: bool) -> None:
    """Reject an existing explicit output before contacting a provider."""
    if target and target.is_file() and not overwrite:
        msg = f"Output exists: {target}. Choose another path or allow overwriting"
        raise BackendError(msg)


def _protect_inputs(request: MediaRequest, target: Path) -> None:
    """Compare file identities, including hard links and case-insensitive aliases."""
    if not target.is_file():
        return
    extras = (
        value for key, value in request.params.items() if key.startswith(("mask", "tail", "last_frame", "end_frame"))
    )
    for source in (*request.images, *extras):
        if not isinstance(source, str | Path) or is_url(str(source)):
            continue
        try:
            if os.path.samefile(target, Path(source).expanduser()):
                msg = f"Output and input are the same file: {target}"
                raise BackendError(msg)
        except FileNotFoundError:
            continue
        except OSError as err:
            msg = f"Cannot compare input and output: {err}"
            raise BackendError(msg) from err


def validate_output(request: MediaRequest) -> None:
    """Validate an explicit target, even on dry runs."""
    check_existing(request.output, request.overwrite)
    if request.output:
        _protect_inputs(request, request.output)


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
        try:
            candidate.open("xb").close()
        except FileExistsError:
            number += 1
            candidate = target.with_stem(f"{target.stem}-{number}")
        else:
            return candidate


def _publish(partial: Path, target: Path, *, overwrite: bool) -> Path:
    """Move a finished temporary file into place without replacing anything unasked."""
    partial.chmod(0o644)
    if not overwrite:
        target = _claim(target)
    partial.replace(target)
    return target


def download(url: str, stream: BinaryIO, *, limit: int, timeout: float) -> str:
    """Bound both advertised and decoded bytes, with one deadline across attempts."""
    deadline = time.monotonic() + timeout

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
            _http.remaining(deadline)
            if stream.tell() + len(chunk) > limit:
                msg = f"Download exceeds the {limit} byte limit"
                raise BackendError(msg)
            stream.write(chunk)
        return str(response.headers.get("content-type", "")).split(";")[0].strip().lower()

    return _http.read(url, save, timeout=timeout, deadline=deadline)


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
    return download(item, stream, limit=MAX_OUTPUT_BYTES, timeout=_http.WRITE_TIMEOUT)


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
            mime not in ("", "application/octet-stream") and not mime.startswith(("image/", "video/", "audio/"))
        ):
            msg = f"Expected media, received {mime or 'nothing'}"
            raise BackendError(msg)
        fallback = ".mp4" if request.operation.endswith("v") else ".png"
        target = output_path(request, SUFFIXES.get(mime, fallback), index=index, count=count)
        if request.overwrite:
            _protect_inputs(request, target)
        return _publish(partial, target, overwrite=request.overwrite)
    finally:
        partial.unlink(missing_ok=True)


def save_media(
    items: Sequence[str | bytes | Path],
    request: MediaRequest,
    *,
    job_id: str | None = None,
    raw: Mapping[str, Any] | None = None,
    verify_video: bool = False,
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
    for index, item in enumerate(items, start=1):
        try:
            files.append(_save_one(item, request, index, len(items), verify_video=verify_video))
        except (BackendError, OSError) as err:
            facts = [f"Generation finished, but output {index} was not saved: {err}"]
            facts += [f"Job: {job_id}"] if job_id else []
            facts += [f"Saved: {', '.join(map(str, files))}"] if files else []
            facts += [f"URLs: {' '.join(urls)}"] if urls else []
            raise BackendError("\n".join(facts)) from err
    return tuple(files), urls
