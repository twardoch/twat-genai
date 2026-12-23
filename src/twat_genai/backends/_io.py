# this_file: src/twat_genai/backends/_io.py
"""Prompts, credentials, input images and output files, shared by all backends."""

from __future__ import annotations

import base64
import binascii
import math
import mimetypes
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit

import httpx
from slugify import slugify

from twat_genai.backends import _http
from twat_genai.backends.base import BackendError, MediaRequest

SLUG_WORDS = 6
SLUG_CHARS = 64
RATIO_LONG_SIDE = 1024
RATIO_STEP = 8
RAW_STRING_CHARS = 2000
BASE64_MEDIA = re.compile(r"[A-Za-z0-9+/]{64}")  # too long without a space to be a message
SUFFIXES = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/avif": ".avif",
    "video/mp4": ".mp4",
    "video/webm": ".webm",
    "video/quicktime": ".mov",
}


def require_extra(module: str, extra: str) -> ModuleType:
    """Import an optional dependency, or name the extra that provides it."""
    try:
        return import_module(module)
    except ImportError as err:
        msg = f"{module} is not installed. Run: uv pip install 'twat-genai[{extra}]'"
        raise BackendError(msg) from err


def api_key(*names: str) -> str:
    """Return the first non-empty environment variable among ``names``."""
    for name in names:
        if value := os.environ.get(name, "").strip():
            return value
    msg = f"No API key. Set {' or '.join(names)}"
    raise BackendError(msg)


def combine_prompt(prompt: str | None, prompt_file: str | Path | None) -> str:
    """Join a UTF-8 prompt file and inline text, file first, with a blank line between."""
    parts = []
    if prompt_file:
        try:
            parts.append(Path(prompt_file).expanduser().read_text(encoding="utf-8").strip())
        except (OSError, UnicodeDecodeError) as err:
            msg = f"Cannot read prompt file {prompt_file}: {err}"
            raise BackendError(msg) from err
    if prompt:
        parts.append(prompt.strip())
    return "\n\n".join(part for part in parts if part)


def parse_size(value: str | Sequence[int]) -> tuple[int, int]:
    """Parse ``WxH`` pixels, ``W:H`` as a ratio with a 1024-pixel long side, or a pair."""
    try:
        if not isinstance(value, str):
            width, height = (int(part) for part in value)
        elif ":" in value:
            across, down = (float(part) for part in value.split(":"))
            scale = RATIO_LONG_SIDE / max(across, down)
            width, height = (int(side * scale) // RATIO_STEP * RATIO_STEP for side in (across, down))
        else:
            width, height = (int(part) for part in value.lower().split("x"))
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        width = height = 0
    if min(width, height) <= 0:
        msg = f"Invalid size {value!r}; use WIDTHxHEIGHT such as 1024x768, or a ratio such as 16:9"
        raise BackendError(msg)
    return width, height


def pop_number(params: dict[str, Any], name: str, default: float) -> float:
    """Remove a param such as ``timeout`` and return it as a finite number, zero or more."""
    value = params.pop(name, default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = -1.0
    if not 0 <= number < math.inf:
        msg = f"{name} must be a number, zero or more, not {value!r}"
        raise BackendError(msg)
    return number


# --- Input images ---


def is_url(source: str) -> bool:
    """Tell http(s) URLs from local paths."""
    return source.lower().startswith(("http://", "https://"))


def check_image_count(request: MediaRequest, maximum: int) -> None:
    """Reject images the model would silently ignore."""
    if len(request.images) > maximum:
        msg = f"{request.operation} with this model takes at most {maximum} image(s), got {len(request.images)}"
        raise BackendError(msg)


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


def read_media(source: str) -> tuple[bytes, str]:
    """Return the bytes and MIME type of a local file or http(s) URL."""
    if is_url(source):
        data = _http.read(source, lambda response: response.read())
    else:
        try:
            data = Path(source).expanduser().read_bytes()
        except OSError as err:
            msg = f"Cannot read input {source}: {err.strerror or err}"
            raise BackendError(msg) from err
    if not data:
        msg = f"Input is empty: {source}"
        raise BackendError(msg)
    mime = sniff_mime(data) or mimetypes.guess_type(urlsplit(source).path)[0]
    if not mime or not mime.startswith(("image/", "video/", "audio/")):
        msg = f"Input is not a recognised media file: {source}"
        raise BackendError(msg)
    return data, mime


def to_base64(source: str) -> str:
    """Encode a local file or URL as bare base64."""
    return base64.b64encode(read_media(source)[0]).decode("ascii")


def make_data_uri(data: bytes, mime: str) -> str:
    """Encode bytes as a data URI."""
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def data_uri(source: str) -> str:
    """Encode a local file or URL as a data URI."""
    return make_data_uri(*read_media(source))


# --- Provider responses ---


def media_items(payload: Mapping[str, Any]) -> list[str]:
    """Collect result URLs and data URIs from the common response shapes.

    Understands a URL or base64 string, ``{"url": …}`` and ``{"b64_json": …}``, alone or in
    a list, under the usual container keys or at the top level.
    """
    found: list[str] = []
    for key in ("images", "videos", "image", "video", "files", "data", "output"):
        value = payload.get(key)
        for item in value if isinstance(value, list) else [value]:
            found += _item_media(item)
    return list(dict.fromkeys(found or _item_media(payload)))


def _item_media(item: object) -> list[str]:
    if isinstance(item, str):
        if is_url(item) or item.startswith("data:"):
            return [item]
        return [f"data:;base64,{item}"] if BASE64_MEDIA.match(item) else []
    if not isinstance(item, Mapping):
        return []
    for key in ("url", "image_url", "video_url"):
        if isinstance(url := item.get(key), str) and url:
            return [url]
    for key in ("b64_json", "image_b64", "video_b64"):
        if isinstance(encoded := item.get(key), str) and encoded:
            return [f"data:;base64,{encoded}"]
    return []


def read_answer(response: httpx.Response) -> tuple[dict[str, Any], list[str] | list[bytes]]:
    """Return ``(raw, items)`` for an endpoint that answers with JSON or with the media itself.

    Checks the declared type, so an error page sent with status 200 is not saved as media.
    """
    mime = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime == "application/json":
        raw = _http.parse_json(response)
        return raw, media_items(raw)
    data = response.content
    if not data or not (sniff_mime(data) or mime.startswith(("image/", "video/", "audio/"))):
        msg = f"Expected media, received {mime or 'unknown data'}: {data[: _http.ERROR_CHARS]!r}"
        raise BackendError(msg)
    return {}, [data]


def compact(value: Any) -> Any:
    """Copy JSON data with long strings, mostly base64 media, replaced by their length."""
    if isinstance(value, Mapping):
        return {key: compact(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [compact(item) for item in value]
    if isinstance(value, str) and len(value) > RAW_STRING_CHARS:
        return f"{value[:40]}… ({len(value)} characters)"
    return value


# --- Output files ---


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


def _write_item(item: str | bytes, stream: Any) -> str:
    """Write one result to ``stream`` and return the MIME type its source declared."""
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

    def save(response: httpx.Response) -> str:
        stream.seek(0)
        stream.truncate()
        for chunk in response.iter_bytes():
            stream.write(chunk)
        return str(response.headers.get("content-type", "")).split(";")[0].strip().lower()

    return _http.read(item, save, timeout=_http.WRITE_TIMEOUT)


def _save_one(item: str | bytes, request: MediaRequest, index: int, count: int) -> Path:
    folder = output_path(request, ".tmp", index=index, count=count).parent
    folder.mkdir(parents=True, exist_ok=True)  # for backends called without the api module
    descriptor, name = tempfile.mkstemp(dir=folder, prefix=".twat-genai-", suffix=".part")
    partial = Path(name)
    try:
        with os.fdopen(descriptor, "w+b") as stream:
            declared = _write_item(item, stream)
            stream.seek(0)
            head = stream.read(16)
        mime = sniff_mime(head) or declared
        if not head or mime.startswith("text/") or mime == "application/json":
            msg = f"Expected media, received {mime or 'nothing'}"
            raise BackendError(msg)
        fallback = ".mp4" if request.operation.endswith("v") else ".png"
        target = output_path(request, SUFFIXES.get(mime, fallback), index=index, count=count)
        return _publish(partial, target, overwrite=request.overwrite)
    finally:
        partial.unlink(missing_ok=True)


def save_media(
    items: Sequence[str | bytes], request: MediaRequest, *, job_id: str | None = None
) -> tuple[tuple[Path, ...], tuple[str, ...]]:
    """Save URLs, data URIs or raw bytes, and return ``(files, urls)`` for the result.

    Each file is written under a temporary name and renamed when complete. The items are
    already paid for, so an error lists what was saved and every URL still to fetch.
    """
    if not items:
        msg = f"The provider returned no media{f' for job {job_id}' if job_id else ''}"
        raise BackendError(msg)
    urls = tuple(item for item in items if isinstance(item, str) and is_url(item))
    files: list[Path] = []
    for index, item in enumerate(items, start=1):
        try:
            files.append(_save_one(item, request, index, len(items)))
        except (BackendError, OSError) as err:
            facts = [f"Generation finished, but output {index} was not saved: {err}"]
            facts += [f"Job: {job_id}"] if job_id else []
            facts += [f"Saved: {', '.join(map(str, files))}"] if files else []
            facts += [f"URLs: {' '.join(urls)}"] if urls else []
            raise BackendError("\n".join(facts)) from err
    return tuple(files), urls
