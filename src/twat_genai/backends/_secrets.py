# this_file: src/twat_genai/backends/_secrets.py
"""Protect credentials read by backends before exposing provider data."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

SECRETS: set[str] = set()
RAW_STRING_CHARS = 2000


def is_url(source: str) -> bool:
    """Tell http(s) URLs from local paths."""
    return source[:8].lower().startswith(("http://", "https://"))


def redact(text: str) -> str:
    """Replace longer keys first in case one is a prefix of another."""
    for secret in sorted(SECRETS, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def compact(value: Any, *, shorten: bool = True) -> Any:
    """Redact JSON data, keeping long strings intact for Python dry runs."""
    if isinstance(value, Mapping):
        return {
            redact(key) if isinstance(key, str) else key: compact(item, shorten=shorten) for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [compact(item, shorten=shorten) for item in value]
    if isinstance(value, str):
        value = redact(value)
        if shorten and len(value) > RAW_STRING_CHARS and not is_url(value):
            return f"{value[:40]}… ({len(value)} characters)"
    return value
