# this_file: src/twat_genai/backends/_mcp_results.py
"""Account replies: inspect a listing, require a clean preparation, or retain paid evidence."""

import json
import re
from collections.abc import Callable, Iterator
from typing import Any, Literal, NamedTuple

from twat_genai.backends import _io
from twat_genai.backends.base import FAILED_STATES, BackendError

type Data = dict[str, Any]
type Kind = Literal["listing", "preparation", "result"]
SIGNED_OUT = re.compile(
    r"not (?:signed in|logged in|authenticated)|(?:sign[ -]?in|log[ -]?in|authentication) required"
    r"|unauthori[sz]ed|authentication failed|(?:signed|logged) out",
    re.I,
)
REFUSAL = re.compile(r"\b(?:error|failed|failure|denied|refused|rejected|insufficient credits)\b", re.I)
# Text the caller wrote is not a verdict.
DESCRIPTIVE = re.compile(r"(?!error)[\w-]*(?:prompt|caption|name|title|description|path|url|label|alt|tag)", re.I)
FAILED = FAILED_STATES | {"fail", "refused"}
COMPLETED = frozenset({"done", "completed", "succeed", "succeeded", "success", "partial_completed"})
BATCH_FIELDS = ("generations", "results", "images", "data", "works", "outputs", "items", "jobs", "creations")


def parse(text: str, executable: str) -> Data:
    """Check for a whole JSON reply independently of what the caller will do with it."""
    if executable == "pollo":
        text = re.sub(r"^[^\[{]*", "", text)
    try:
        value = json.loads(text)
    except ValueError:
        if executable != "mcx-heygen":
            raise
        value, _ = json.JSONDecoder().raw_decode(text, text.index("{"))
    if isinstance(value, list):
        return {"items": value}
    if not isinstance(value, dict):
        raise ValueError
    return value


def refused(row: Data) -> bool:
    return (
        any(str(row.get(k, "")).lower() in ("false", "0") for k in ("ok", "success"))
        or row.get("failed") is True
        or any(row.get(k) for k in ("isError", "error", "errors", "error_message"))
        or any(str(row.get(k, "")).strip().lower() in FAILED for k in ("state", "status"))
        or bool(SIGNED_OUT.search(str(row.get("message", ""))))
    )


def selected(row: Data) -> Data:
    """Check only the object actually used from a listing."""
    if refused(row):
        raise BackendError(str(_io.compact(row)))
    return row


def _verdict(text: str, find: Callable[[str], object]) -> bool:
    """A single word is a verdict only on its own: file names, links and IDs may contain "error"."""
    text = text.strip()
    if " " not in text:
        text, find = re.sub(r"^\W+|\W+$", "", text), REFUSAL.fullmatch
    return bool(SIGNED_OUT.search(text) or find(text))


def _check(value: object, key: str = "") -> None:
    """Before spending, inspect every branch, including JSON inside text blocks."""
    if key == "text":
        if not isinstance(value, str) or value.strip().lower() in ("", "false", "null"):
            raise BackendError(str(value))
        if value.lstrip().startswith(("{", "[")):
            value = parse(value, "")
    if isinstance(value, dict):
        if not isinstance(value.get("structuredContent", {}), (dict, list)):
            raise BackendError(str(value))
        content = value.get("content", [])
        if not isinstance(content, list) or not all(isinstance(b, dict) for b in content):
            raise BackendError(str(value))
        if value.get("type") == "text" and "text" not in value:
            raise BackendError(str(value))
        for field, item in selected(value).items():
            if not (isinstance(item, str) and DESCRIPTIVE.fullmatch(field)):
                _check(item, field)
    elif isinstance(value, list):
        for item in value:
            _check(item)
    elif isinstance(value, str) and _verdict(value, REFUSAL.search):
        raise BackendError(value)


def _layers(envelope: Data, exe: str) -> Iterator[Data]:
    """Unpack each layer independently. A broken sibling cannot erase a result."""
    content = envelope.pop("content", [])
    nested = [envelope.pop("structuredContent", None)]
    if exe == "kling":
        nested.append(envelope.pop("body", None))
    if envelope:
        yield envelope
    for value in nested:
        if isinstance(value, dict):
            yield from _layers(value, exe)
        elif isinstance(value, list):
            yield {"items": value}
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict) or block.get("type", "text") != "text":
            continue
        if refused(block):
            yield block
        text = block.get("text")
        if not isinstance(text, str):
            continue
        try:
            if exe == "mcx-tobyflow" and text.startswith("IMAGE "):
                yield {"images": [json.loads(text[6:])]}
            else:
                value = text.partition("\n")[2] if text.startswith("GENERATION SUMMARY") else text
                yield from _layers(parse(value, ""), exe)
        except ValueError:
            if exe == "mcx-higgsfield" and (ids := re.findall(r"(?m)^- ([0-9a-fA-F-]{36})\b", text)):
                yield {"job_ids": ids}
            elif _verdict(text, REFUSAL.match):
                yield {"error": text}
            else:
                yield {"content": [text]}


def decode(text: str, executable: str, *, kind: Kind) -> Data:
    envelope = parse(text, executable)
    if kind == "preparation":
        _check(envelope)
    layers = list(_layers(envelope, executable))
    data: Data = {}
    for layer in layers:
        if kind == "listing":
            selected(layer)
        for key, value in layer.items():
            previous = data.get(key)
            if isinstance(previous, list) and previous:
                if isinstance(value, list):
                    data[key] = previous + [item for item in value if item not in previous]
            elif value or not previous:
                data[key] = value
    if kind == "result":
        _merge_results(data, layers, executable)
    return data


def _merge_results(data: Data, layers: list[Data], exe: str) -> None:
    """Keep contradictory reports separate so a refusal cannot invalidate completed siblings."""
    reports = []
    for layer in layers:
        if (batch_rows(layer) or status(layer, COMPLETED).outcome != "unreadable") and layer not in reports:
            reports.append(layer)
    if len(reports) > 1 or (reports and len(layers) > 1 and media(reports[0])):
        data["reports"] = reports
    else:
        if reports:
            data.update(reports[0])
        data.pop("reports", None)

    accepted = [layer for layer in layers if not refused(layer)]
    for fallback in (False, True):
        for sources in (accepted, layers):
            ids = [job for layer in sources for job in job_ids(layer, fallback=fallback)]
            if ids:
                if ids != job_ids(data):
                    data["job_ids"] = list(dict.fromkeys(ids))
                return
    if exe == "mcx-tobyflow" and any(
        data.get(k) for k in ("delivery_failed", "generated_result_count", "result_count")
    ):
        return
    outcomes = {s.outcome for layer in reports for s in states_of(layer, COMPLETED)}
    if "failed" in outcomes and "completed" not in outcomes:
        raise BackendError(str(_io.compact(data)))


JOB_FIELDS = ("job_ids", "jobIds", "task_ids", "taskIds", "job_id", "jobId", "task_id", "taskId")
JOB_GROUPS = ("job", "task", "generation", "creation", "jobs", "tasks", "creations", "results", "generations", "data")


def job_ids(data: Data, *, fallback: bool = True) -> list[str]:
    """Prefer explicit job handles over the generic id of an input or preview."""
    for key in (*JOB_FIELDS, "generationId", "generation_id", "video_id", "identifier"):
        value = data.get(key)
        values = value if isinstance(value, list) else [value]
        ids = [str(v) for v in values if type(v) in (str, int) and str(v).strip()]
        if ids:
            return ids
    for key in (*JOB_GROUPS, "items"):
        value = data.get(key)
        children = [row for row in (value if isinstance(value, list) else [value]) if isinstance(row, dict)]
        if any(job_ids(row, fallback=fallback) for row in children):
            # One explicit handle must not hide a sibling job that only has a generic id.
            named = key in ("jobs", "tasks", "generations", "creations")
            return [job for row in children for job in job_ids(row, fallback=fallback or (named and "status" in row))]
    if fallback:
        for key in ("image_id", "id"):
            value = data.get(key)
            if type(value) in (str, int) and str(value).strip():
                return [str(value)]
    return []


def _without_failed(value: object) -> object:
    if isinstance(value, list):
        return [item for item in value if not (isinstance(item, dict) and refused(item))]
    return None if isinstance(value, dict) and refused(value) else value


def media(data: Data) -> list[str]:
    """Only walk result containers. Inputs and previews may also contain URLs."""
    if isinstance(data.get("rawUrl"), str) and _io.is_url(data["rawUrl"]):
        return [data["rawUrl"]]
    result = []
    data = {key: _without_failed(value) for key, value in data.items()}
    fields = ("output", "result", "videos", "files", "urls", "media", "output_url", "outputUrl", "imageUrl", "videoUrl")
    for key in (*BATCH_FIELDS, *fields):
        value = data.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                result.extend(media(item))
            elif isinstance(item, str) and _io.is_url(item):
                result.append(item)
    return list(dict.fromkeys(result or _io.media_items(data)))


def unfinished(data: Data) -> bool:
    """Find a listed job that still runs, even beside finished output."""
    rows = [row for key in JOB_GROUPS for row in (data[key] if isinstance(data.get(key), list) else [data.get(key)])]
    return any(isinstance(row, dict) and status(row, COMPLETED).outcome == "running" for row in rows)


class Status(NamedTuple):
    outcome: Literal["running", "completed", "failed", "unreadable"]
    word: str
    body: Data
    position: int | None = None


def status(reply: Data, completed: frozenset[str]) -> Status:
    """Only explicit success can authorise a download, even if a preview URL is present."""
    word = reply.get("status", reply.get("state"))
    word = word.strip() if isinstance(word, str) else ""
    if refused(reply):
        return Status("failed", word or "error", reply)
    for key in ("generation", "task", "job", "data"):
        nested = reply.get(key)
        if isinstance(nested, dict) and ("status" in nested or "state" in nested or refused(nested)):
            child = status(nested, completed)
            if child.outcome == "failed" or not word or word.lower() in completed:
                return child
    if word.lower() in completed:
        return Status("completed", word, reply)
    if word:
        return Status("running", word, reply)
    return Status("unreadable", "unreadable", reply)


def batch_rows(data: Data, field: str = "") -> list[Data]:
    rows = []
    for key in BATCH_FIELDS:
        values = data.get(key)
        if isinstance(values, list) and (
            key == field or any(isinstance(v, dict) and ("status" in v or "state" in v or refused(v)) for v in values)
        ):
            rows.extend(v if isinstance(v, dict) else {} for v in values)
    return rows


def states_of(reply: Data, completed: frozenset[str], field: str = "") -> list[Status]:
    parent = status(reply, completed)
    rows = batch_rows(parent.body, field)
    if not rows:
        return [parent]
    states = [status(row, completed)._replace(position=i) for i, row in enumerate(rows, 1)]
    if parent.outcome in ("failed", "running"):
        states.append(parent)
    return states
