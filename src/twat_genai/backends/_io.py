# this_file: src/twat_genai/backends/_io.py
"""Prompts, credentials, input images and output files, shared by all backends."""

from __future__ import annotations

import base64
import math
import mimetypes
import os
import re
from collections.abc import Mapping, Sequence
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit

import httpx

from twat_genai.backends import _http
from twat_genai.backends._output import (
    Recovery,
    download,
    output_path,
    prepare_output,
    recover,
    save_media,
    slug,
    sniff_mime,
    validate_output,
)
from twat_genai.backends._secrets import SECRETS, compact, is_url, redact_reply
from twat_genai.backends.base import BackendError, MediaRequest

__all__ = [
    "Recovery",
    "api_key",
    "check_image_count",
    "combine_prompt",
    "compact",
    "data_uri",
    "image_file",
    "is_local_media",
    "is_url",
    "make_data_uri",
    "media_items",
    "output_path",
    "parse_size",
    "pop_number",
    "prepare_output",
    "read_answer",
    "read_media",
    "recover",
    "require_extra",
    "save_media",
    "slug",
    "sniff_mime",
    "to_base64",
    "validate_output",
]

MAX_INPUT_BYTES = 100 * 1024**2
RATIO_LONG_SIDE = 1024
RATIO_STEP = 8
BASE64_MEDIA = re.compile(r"[A-Za-z0-9+/]{64}")  # too long without a space to be a message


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
            parts = value.split(maxsplit=1)
            if len(parts) == 2:
                SECRETS.update((value, parts[1]))
            elif len(value) >= 8:
                SECRETS.add(value)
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
    except (TypeError, ValueError, OverflowError):
        number = -1.0
    if not 0 <= number < math.inf:
        msg = f"{name} must be a number, zero or more, not {value!r}"
        raise BackendError(msg)
    return number


# --- Input images ---


def check_image_count(request: MediaRequest, maximum: int) -> None:
    """Reject images the model would silently ignore."""
    if len(request.images) > maximum:
        msg = f"{request.operation} with this model takes at most {maximum} image(s), got {len(request.images)}"
        raise BackendError(msg)


def is_local_media(source: str, *, allow_id: bool = False) -> bool:
    """Check a CLI upload without reading a whole video or mistaking paths for asset IDs."""
    if is_url(source):
        return False
    path = Path(source).expanduser()
    if path.is_file():
        with path.open("rb") as stream:
            if stream.read(1):
                return True
        msg = f"Input is empty: {source}"
        raise BackendError(msg)
    if allow_id and source.strip() and "/" not in source and "\\" not in source and not path.exists():
        mime = mimetypes.guess_type(source)[0] or ""
        if not mime.startswith(("image/", "video/", "audio/")):
            return False
    msg = f"Input media not found: {source}"
    raise BackendError(msg)


def read_media(source: str) -> tuple[bytes, str]:
    """Return the bytes and MIME type of a local file or http(s) URL."""
    if is_url(source):
        with BytesIO() as stream:
            download(source, stream, limit=MAX_INPUT_BYTES)
            data = stream.getvalue()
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


def image_file(source: str) -> tuple[str, bytes, str]:
    """Read an image as a multipart upload without forwarding URL parameters."""
    data, mime = read_media(source)
    if not mime.startswith("image/"):
        msg = f"Expected an image: {source}"
        raise BackendError(msg)
    name = Path(urlsplit(source).path if is_url(source) else source).name
    return name or "image", data, mime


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
        msg = f"Expected media, received {mime or 'unknown data'}: {redact_reply(response.text)[: _http.ERROR_CHARS]!r}"
        raise BackendError(msg)
    return {}, [data]
