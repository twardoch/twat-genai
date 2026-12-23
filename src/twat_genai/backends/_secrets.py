# this_file: src/twat_genai/backends/_secrets.py
"""Protect credentials read by backends before exposing provider data."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

SECRETS: set[str] = set()
RAW_STRING_CHARS = 2000
# Paging and upload tokens stay readable because the next call needs them.
NAMED = r"(?:access|auth|refresh|session|bearer|id|api|user|login|client|oauth|mcp)[_-]?token"
SENSITIVE = r"[\w-]*(?:secret(?:[_-]?(?:access[_-]?)?key)?|password|api[ _-]?key|authorization)s?"
PRIVATE = rf"(?:{NAMED}|[_-]?token|{SENSITIVE}|[\w-]*(?:cookie|email|credential)s?)"
PRIVATE_KEY = re.compile(PRIVATE, re.I)
# Error text may hold JSON inside JSON (escaped quotes), a Python repr or a value cut off before its closing quote.
PRIVATE_JSON = re.compile(
    rf"""((?<!\\)(?P<quote>\\*["']){PRIVATE}(?P=quote)\s*:\s*\[?\s*(?P<open>\\*["']))(?:(?!(?<!\\)(?P=open)).)*((?P=open)|\Z)""",
    re.I | re.S,
)
# The start of an object or list under a private name.
PRIVATE_BLOCK = re.compile(
    rf"""(?:(?<!\\)(?P<quote>\\*["']){PRIVATE}(?P=quote)"""
    rf"""|(?<![\w-])(?:{NAMED}|{SENSITIVE}|credentials?))\s*[=:]\s*(?=[{{\[])""",
    re.I,
)
BLOCK_PART = re.compile(r"""(?P<escape>\\*)(?P<mark>["'])|[{}\[\]]""")
# Links stay whole: a signed result link is the user's own download.
PRIVATE_TEXT = re.compile(
    r"""(?P<link>https?://[^\s"'<>\\,;]+)"""
    # A cookie may hold several values.
    r"""|(?<![\w-])(?P<cookie>(?:Set-)?Cookie\s*[=:]\s*)(?:=\s*\\*"[^"\\\r\n]*\\*"|[^"'\\\r\n])+"""
    # A bare "token" may also be needed to resume or to read the next page.
    r"|(?P<name>(?:"
    rf"(?<![\w-])(?:{NAMED}|{SENSITIVE})\s*[=:]"
    r"|(?<![\w-])(?<!resume )(?<!page )(?<!paging )(?<!next )(?<!continuation )(?<!upload )token\s*="
    rf"""|(?<![\w-])--(?:{NAMED}|token|{SENSITIVE})(?:=|\\*["']?,?\s(?!\s*-))"""
    r")\s*(?:(?:Bearer|Basic|Key)\s+)?)"
    r"""(?:(?P<open>\\*["'])(?=[^\s,:}\])])(?:(?!(?P=open)).)*(?:(?P=open)|\Z)|[^\s"'\\&,;{}\[\]()]+)"""
    r"|(?<![\w.+%-])[\w.+%-]+@(?:[\w-]+\.)+(?!(?:png|jpe?g|webp|gif|svg|mp4|mov|webm)\b)[A-Za-z]{2,}\b",
    re.I | re.S,
)


def is_url(source: str) -> bool:
    """Tell http(s) URLs from local paths."""
    return source[:8].lower().startswith(("http://", "https://"))


def redact(text: str) -> str:
    """Hide known keys only, so job IDs stay usable. Longer keys go first in case one is a prefix of another."""
    for secret in sorted(SECRETS, key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def _block_end(text: str, start: int) -> int:
    """Where the object or list at ``start`` closes. If that is unclear, the end of the text."""
    depth, opened, mark = 0, -1, ""  # how many backslashes precede the quote of the string we are in
    for part in BLOCK_PART.finditer(text, start):
        if part["mark"]:
            slashes = len(part["escape"])
            if opened < 0:
                opened, mark = slashes, part["mark"]
            elif part["mark"] == mark:
                if slashes == opened:
                    opened = -1
                elif slashes < opened or slashes % (2 * opened + 2) == opened:
                    break  # The text was cut off, or a backslash may end the string.
        elif opened < 0:
            depth += 1 if part[0] in "{[" else -1
            if not depth:
                return part.end()
    return len(text)


def _hide_blocks(text: str) -> str:
    shown, end = [], 0
    while found := PRIVATE_BLOCK.search(text, end):
        quote = found["quote"] or ""
        shown.append(f"{text[end : found.end()]}{quote}***{quote}")
        end = _block_end(text, found.end())
    return "".join(shown) + text[end:]


def redact_reply(text: str) -> str:
    """Hide credentials and account data in provider text before anyone sees it."""
    text = PRIVATE_JSON.sub(r"\1***\4", _hide_blocks(redact(text)))
    return PRIVATE_TEXT.sub(lambda found: found["link"] or f"{found['name'] or found['cookie'] or ''}***", text)


def _hide(value: Any) -> Any:
    """Hide text, whole objects and every entry of a list."""
    if isinstance(value, list | tuple):
        return ["***" if item else item for item in value]
    return "***" if value and isinstance(value, str | Mapping) else value


def compact(value: Any, *, shorten: bool = True, reply: bool = True) -> Any:
    """Redact JSON data. In our own payloads (``reply=False``) keep the caller's text as written."""
    if isinstance(value, Mapping):
        return {
            redact(key) if isinstance(key, str) else key: _hide(item)
            if isinstance(key, str)
            and PRIVATE_KEY.fullmatch(redact(key))
            and isinstance(item, str | list | tuple | Mapping)
            else compact(item, shorten=shorten, reply=reply)
            for key, item in value.items()
        }
    if isinstance(value, list | tuple):
        return [compact(item, shorten=shorten, reply=reply) for item in value]
    if isinstance(value, str):
        value = redact_reply(value) if reply and not is_url(value) else redact(value)
        if shorten and len(value) > RAW_STRING_CHARS and not is_url(value):
            return f"{value[:40]}… ({len(value)} characters)"
    return value
