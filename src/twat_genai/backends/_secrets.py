# this_file: src/twat_genai/backends/_secrets.py
"""Protect credentials read by backends before exposing provider data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

SECRETS: set[str] = set()
RAW_STRING_CHARS = 2000
# Paging and upload tokens stay readable because the next call needs them.
PRIVATE = (
    r"(?:(?:access|auth|refresh|session|bearer|id|api)?[_-]?token"
    r"|[\w-]*(?:secret|password|api[_-]?key|authorization|cookie|email))"
)
PRIVATE_KEY = re.compile(PRIVATE, re.I)
PRIVATE_JSON = re.compile(rf'("{PRIVATE}"\s*:\s*)"(?:[^"\\]|\\.)*"', re.I)


def is_url(source: str) -> bool:
    """Tell http(s) URLs from local paths."""
    return source[:8].lower().startswith(("http://", "https://"))


def redact(text: str) -> str:
    """Replace longer keys first in case one is a prefix of another."""
    for secret in sorted(SECRETS, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def redact_reply(text: str) -> str:
    """Hide credentials in a whole provider reply before it becomes an error message."""
    return PRIVATE_JSON.sub(r'\1"***"', redact(text))


def compact(value: Any, *, shorten: bool = True) -> Any:
    """Redact JSON data, keeping long strings intact for Python dry runs."""
    if isinstance(value, Mapping):
        return {
            redact(key) if isinstance(key, str) else key: "***"
            if item and isinstance(item, str) and isinstance(key, str) and PRIVATE_KEY.fullmatch(key)
            else compact(item, shorten=shorten)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [compact(item, shorten=shorten) for item in value]
    if isinstance(value, str):
        value = redact(value)
        if shorten and len(value) > RAW_STRING_CHARS and not is_url(value):
            return f"{value[:40]}… ({len(value)} characters)"
    return value
