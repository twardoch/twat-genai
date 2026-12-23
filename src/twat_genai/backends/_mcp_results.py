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
# Links and media file names inside a sentence say nothing about the outcome.
NAMES = re.compile(r"https?://[^\s;|]+|[^\s:;,=|]{1,200}\.(?:png|jpe?g|webp|gif|svg|mp4|mov|webm|mp3|wav)\b", re.I)
# The last word of a field that names something. Such a value may contain "error" without reporting one.
REFERENCE = frozenset(
    {"id", "ids", "identifier", "uuid", "key", "file", "filename", "path", "url", "uri", "href", "src"}
)
COMPLETED = frozenset({"done", "completed", "succeed", "succeeded", "success", "partial_completed"})
RUNNING = frozenset(
    {"queued", "in_queue", "pending", "waiting", "submitted", "accepted", "scheduled", "created", "starting", "started"}
    | {"preparing", "running", "processing", "in_progress", "generating", "rendering", "throttled", "active", "new"}
)
BATCH_FIELDS = ("generations", "results", "images", "data", "works", "outputs", "items", "jobs", "creations")
OUTPUT_FIELDS = ("url", "output", "output_url", "outputUrl")
RESULT_FIELDS = (
    *BATCH_FIELDS,
    *("output", "result", "videos", "files", "urls", "media", "output_url", "outputUrl", "imageUrl", "videoUrl"),
)
# A list of strings under any other field, such as tags, describes the input.
VERDICT_LIST = re.compile(
    rf"(?:|{'|'.join(BATCH_FIELDS)}|[\w-]*(?:message|error|reason|code|text|detail|status|state|warning|alert|response)s?)",
    re.I,
)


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


def _verdict(text: str, find: Callable[[str], object], *, reference: bool) -> bool:
    """In a name, link or ID a single word is a verdict only on its own: it may contain "error"."""
    if reference and len(text.split()) == 1:
        text, find = re.sub(r"^\W+|\W+$", "", text), REFUSAL.fullmatch
    else:
        text = re.sub(r"[\s_-]+", " ", NAMES.sub(" ", text)).strip()
    return bool(SIGNED_OUT.search(text) or find(text))


def _is_reference(field: str) -> bool:
    words = [word.lower() for word in re.findall(r"[A-Z]?[a-z0-9]+|[A-Z]+(?![a-z])", field)]
    return bool(words) and words[-1] in REFERENCE and "error" not in words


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
        if VERDICT_LIST.fullmatch(key) or not all(isinstance(item, str) for item in value):
            for item in value:
                _check(item)
    elif isinstance(value, str) and _verdict(value, REFUSAL.search, reference=_is_reference(key)):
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
            elif _verdict(text, REFUSAL.match, reference=True):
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
HANDLES = (*JOB_FIELDS, "generationId", "generation_id", "video_id", "identifier")
GENERIC = ("image_id", "id")
JOB_GROUPS = ("job", "task", "generation", "creation", "jobs", "tasks", "creations", "results", "generations", "data")


def field_ids(data: Data, fields: tuple[str, ...]) -> list[str]:
    """The usable IDs in the row's own fields, without looking at nested rows."""
    values = [v for key in fields for v in (data[key] if isinstance(data.get(key), list) else [data.get(key)])]
    return [str(v) for v in values if type(v) in (str, int) and str(v).strip()]


def _is_input(row: object) -> bool:
    return isinstance(row, dict) and (
        str(row.get("type", "")).lower() == "input" or str(row.get("status", "")).lower() == "uploaded"
    )


def job_ids(data: Data, *, fallback: bool = True) -> list[str]:
    """Prefer explicit job handles over the generic id of an input or preview."""
    for key in HANDLES:
        if ids := field_ids(data, (key,)):
            return ids
    for key in (*JOB_GROUPS, "items"):
        value = data.get(key)
        children = [
            row
            for row in (value if isinstance(value, list) else [value])
            if isinstance(row, dict) and not _is_input(row)
        ]
        if any(job_ids(row, fallback=fallback) for row in children):
            # One explicit handle must not hide a sibling job that only has a generic id.
            return [
                job
                for row in children
                for job in job_ids(row, fallback=fallback or bool(row.keys() & {"status", "state"}))
            ]
    return field_ids(data, GENERIC)[:1] if fallback else []


def _failed(value: object) -> bool:
    if isinstance(value, list):
        return bool(value) and all(_failed(item) for item in value)
    return isinstance(value, dict) and (refused(value) or result_failed(value))


def result_failed(data: Data) -> bool:
    """Whether a result container reports a failure and nothing else was delivered."""
    return any(_failed(data.get(key)) for key in RESULT_FIELDS) and not media(data)


def _without_inputs(value: object) -> object:
    if isinstance(value, list):
        return [item for item in value if not _is_input(item)]
    return None if _is_input(value) else value


def _without_failed(value: object) -> object:
    if isinstance(value, list):
        return [item for item in value if not _failed(item)]
    return None if _failed(value) else value


def media(data: Data) -> list[str]:
    """Only walk result containers. Inputs and previews may also contain URLs."""
    if isinstance(data.get("rawUrl"), str) and _io.is_url(data["rawUrl"]):
        return [data["rawUrl"]]
    result = []
    data = {key: _without_inputs(value) for key, value in data.items()}
    good = {key: _without_failed(value) for key, value in data.items()}
    if any(data.get(key) and not good[key] for key in RESULT_FIELDS):
        # When the result itself failed, an image field shows the input.
        good = {key: good[key] for key in OUTPUT_FIELDS if key in good}
    for key in RESULT_FIELDS:
        value = good.get(key)
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, dict):
                result.extend(media(item))
            elif isinstance(item, str) and _io.is_url(item):
                result.append(item)
    return list(dict.fromkeys(result or _io.media_items(good)))


class Status(NamedTuple):
    outcome: Literal["running", "completed", "failed", "unreadable"]
    word: str
    body: Data
    position: int | None = None
    label: str = ""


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


def running_rows(data: Data) -> list[Status]:
    """Find listed jobs that still run beside finished output. An unknown word there may mean anything."""
    rows = [row for key in JOB_GROUPS for row in (data[key] if isinstance(data.get(key), list) else [data.get(key)])]
    states = [status(row, COMPLETED) for row in rows if isinstance(row, dict) and not _is_input(row)]
    return [
        s._replace(position=0)
        for s in states
        if s.outcome == "running" and re.sub(r"[\s-]+", "_", s.word.lower()) in RUNNING
    ]


def batch_rows(data: Data, field: str = "") -> list[Data]:
    rows: list[Data] = []
    for key in BATCH_FIELDS:
        values = _without_inputs(data.get(key))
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
