# this_file: src/twat_genai/backends/_mcp_results.py
"""Decode account CLI envelopes and separate job IDs from result media."""

import json
import re
from typing import Any, Literal, NamedTuple

from twat_genai.backends import _io
from twat_genai.backends.base import FAILED_STATES, BackendError

type Data = dict[str, Any]
SIGNED_OUT = re.compile(r"not (?:signed|logged) in|sign[ -]?in required|unauthori[sz]ed|authentication failed", re.I)
TOBY_TERMINAL = ("completed", "failed", "cancelled")
BATCH_FIELDS = ("generations", "results", "images", "data", "works", "outputs")


def batch_field(data: Data) -> str:
    """Distinguish per-item states from ordinary lists of output URLs."""
    for key in BATCH_FIELDS:
        rows = data.get(key)
        if isinstance(rows, list) and any(isinstance(r, dict) and ("status" in r or "state" in r) for r in rows):
            return key
    return ""


def _refused(data: Data) -> bool:
    return data.get("ok") is False or data.get("success") is False


def _has_failure(data: Data) -> bool:
    """A failed upload can still include a usable-looking identifier.

    Lists under "items" and "data" are catalogues, where one dead entry says nothing about the call.
    """
    failed = FAILED_STATES | {"fail"}
    for key in (*BATCH_FIELDS, "creation", "creations", "uploads"):
        value = data.get(key)
        if key == "data" and isinstance(value, list):
            continue
        for row in value if isinstance(value, list) else [value]:
            if isinstance(row, dict) and status(row, frozenset(), failed).outcome == "failed":
                return True
    return status(data, frozenset(), failed).outcome == "failed"


def decode(text: str, executable: str, *, allow_partial: bool = False) -> Data:
    if executable == "pollo":
        text = re.sub(r"^[^\[{]*", "", text)
    try:
        envelope = json.loads(text)
    except ValueError:
        if executable != "mcx-heygen":
            raise
        envelope, _ = json.JSONDecoder().raw_decode(text, text.index("{"))
    if isinstance(envelope, list):
        envelope = {"items": envelope}
    if not isinstance(envelope, dict):
        raise ValueError
    result = _unwrap(envelope, executable)
    refused = _refused(envelope) or _refused(result)
    if allow_partial and not refused and executable == "mcx-tobyflow" and result.get("status") in TOBY_TERMINAL:
        return result
    if not allow_partial and (_has_failure(result) or (result is not envelope and _has_failure(envelope))):
        raise BackendError(text)
    error = result.get("error") or envelope.get("error") or envelope.get("isError")
    if refused or error or SIGNED_OUT.search(str(result.get("message", ""))):
        if allow_partial and batch_field(result):
            reason = error or result.get("message") or envelope.get("message") or envelope.get("reason") or True
            return {**result, "error": reason}
        raise BackendError(text)
    if executable == "kling" and (envelope.get("ok") is not True or not isinstance(envelope.get("body"), dict)):
        raise ValueError
    return result


def _unwrap(envelope: Data, executable: str) -> Data:
    if executable == "kling":
        body = envelope.get("body")
        return body if isinstance(body, dict) else envelope
    data = envelope.get("structuredContent") or {}
    if not isinstance(data, dict):
        if _refused(envelope):
            return envelope
        raise ValueError
    content = envelope.get("content", [])
    if not isinstance(content, list) or any(
        isinstance(block, dict) and block.get("type") == "text" and not isinstance(block.get("text"), str)
        for block in content
    ):
        if not (_refused(envelope) or _refused(data)):
            raise ValueError
        content = []
    texts = [block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"]
    for text_block in texts:
        value = text_block
        if executable == "mcx-tobyflow":
            if value.startswith("IMAGE "):
                data.setdefault("images", []).append(json.loads(value[6:]))
                continue
            if value.startswith("GENERATION SUMMARY"):
                value = value.partition("\n")[2]
        try:
            block = json.loads(value)
        except ValueError:
            if SIGNED_OUT.search(value):
                data["error"] = value
            continue
        if data and executable != "mcx-tobyflow":
            # Structured results take precedence, but accompanying text can still refuse the request.
            if isinstance(block, dict) and _has_failure(block):
                data["error"] = block.get("error") or block.get("message") or block.get("reason") or True
        elif isinstance(block, dict):
            data.update(block)
        elif isinstance(block, list):
            data["items"] = block
    if executable == "mcx-higgsfield" and (ids := re.findall(r"(?m)^- ([0-9a-fA-F-]{36})\b", "\n".join(texts))):
        data["job_ids"] = ids
    if texts and envelope.get("structuredContent"):
        data.setdefault("content", texts)
    if data and batch_field(envelope) and not batch_field(data):
        return envelope | data
    return data or envelope


def job_ids(data: Data) -> list[str]:
    for key in ("job_ids", "jobIds", "task_ids", "taskIds"):
        if isinstance(data.get(key), list) and data[key]:
            return list(map(str, data[key]))
    for key in (
        "job_id",
        "jobId",
        "task_id",
        "taskId",
        "generationId",
        "generation_id",
        "video_id",
        "identifier",
    ):
        if isinstance(data.get(key), (str, int)) and str(data[key]):
            return [str(data[key])]
    for key in (
        "job",
        "task",
        "generation",
        "creation",
        "jobs",
        "tasks",
        "creations",
        "results",
        "generations",
        "data",
    ):
        value = data.get(key)
        ids = [
            jid
            for item in (value if isinstance(value, list) else [value])
            if isinstance(item, dict)
            for jid in job_ids(item)
        ]
        if ids:
            return ids
    value = data.get("id")
    return [str(value)] if isinstance(value, (str, int)) and str(value) else []


def media(data: Data) -> list[str]:
    """Only walk result containers. Inputs and previews may also contain URLs."""
    if isinstance(data.get("rawUrl"), str) and _io.is_url(data["rawUrl"]):
        return [data["rawUrl"]]
    result = []
    for key in (
        "output",
        "outputs",
        "results",
        "result",
        "generations",
        "works",
        "data",
        "images",
        "videos",
        "files",
        "urls",
        "media",
        "output_url",
        "outputUrl",
        "imageUrl",
        "videoUrl",
    ):
        value = data.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                result.extend(media(item))
            elif isinstance(item, str) and _io.is_url(item):
                result.append(item)
    return list(dict.fromkeys(result or _io.media_items(data)))


class Status(NamedTuple):
    outcome: Literal["running", "completed", "failed", "unreadable"]
    word: str
    body: Data
    position: int | None = None


def status(reply: Data, completed: frozenset[str], failed: frozenset[str]) -> Status:
    """Only explicit success can authorise a download, even if a preview URL is present."""
    word = reply.get("status", reply.get("state"))
    word = word.strip() if isinstance(word, str) else ""
    if word.lower() in failed or reply.get("error") or _refused(reply):
        return Status("failed", word or "error", reply)
    for key in ("generation", "task", "job", "data"):
        nested = reply.get(key)
        if isinstance(nested, dict) and (
            "status" in nested or "state" in nested or nested.get("error") or _refused(nested)
        ):
            child = status(nested, completed, failed)
            if child.outcome == "failed" or not word or word.lower() in completed:
                return child
    if word.lower() in completed:
        return Status("completed", word, reply)
    if word:
        return Status("running", word, reply)
    return Status("unreadable", "unreadable", reply)
