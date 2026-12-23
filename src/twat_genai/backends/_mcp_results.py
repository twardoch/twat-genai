# this_file: src/twat_genai/backends/_mcp_results.py
"""Decode account CLI envelopes and separate job IDs from result media."""

import json
import re
from typing import Any

from twat_genai.backends import _io
from twat_genai.backends.base import BackendError

type Data = dict[str, Any]


def decode(text: str, executable: str) -> Data:
    if executable in ("mcx-heygen", "pollo"):
        text = re.sub(r"^[^\[{]*", "", text)
    envelope = json.loads(text)
    if isinstance(envelope, list):
        return {"items": envelope}
    if not isinstance(envelope, dict) or envelope.get("ok") is False:
        raise ValueError
    if executable == "kling":
        if envelope.get("ok") is not True or not isinstance(envelope.get("body"), dict):
            raise ValueError
        body: Data = envelope["body"]
        return body
    data = envelope.get("structuredContent") or {}
    if not isinstance(data, dict):
        raise ValueError
    texts = [
        block["text"]
        for block in envelope.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    for text_block in texts:
        value = text_block
        if executable == "mcx-tobyflow":
            if value.startswith("IMAGE "):
                data.setdefault("images", []).append(json.loads(value[6:]))
                continue
            if value.startswith("GENERATION SUMMARY"):
                value = value.partition("\n")[2]
        elif data:
            break
        try:
            block = json.loads(value)
        except ValueError:
            continue
        if isinstance(block, dict):
            data.update(block)
        elif isinstance(block, list):
            data["items"] = block
    if executable == "mcx-higgsfield" and (ids := re.findall(r"(?m)^- ([0-9a-fA-F-]{36})\b", "\n".join(texts))):
        data["job_ids"] = ids
    if envelope.get("isError") and not (
        executable == "mcx-tobyflow" and data.get("status") in ("completed", "failed", "cancelled")
    ):
        raise ValueError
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


def completed(reply: Data) -> Data | None:
    """Keep waiting if a status response also includes a preview or input URL."""
    body = reply
    for key in ("generation", "task", "job", "data"):
        nested = reply.get(key)
        if isinstance(nested, dict) and ("status" in nested or "state" in nested):
            body = nested
            break
    status = str(body.get("status", body.get("state", ""))).lower()
    if status in {"failed", "error", "cancelled", "canceled", "rejected", "failure"}:
        msg = f"Generation failed: {_io.compact(reply)}"
        raise BackendError(msg)
    if (
        status
        in {
            "pending",
            "queued",
            "queuing",
            "running",
            "processing",
            "submitted",
            "starting",
            "in_progress",
            "in-progress",
            "waiting",
            "created",
        }
        or body.get("allTerminal") is False
    ):
        return None
    return body
