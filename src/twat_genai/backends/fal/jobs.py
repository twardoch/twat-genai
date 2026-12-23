# this_file: src/twat_genai/backends/fal/jobs.py
"""fal's queue: submit once, poll, fetch. The SDK is used for uploads only.

The SDK's own ``submit`` retries a failed POST up to ten times, which can pay for the
same job more than once, so jobs go through `_http.submit_json` instead.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, cast

from twat_genai.backends import _http, _io
from twat_genai.backends.base import BackendError, Operation
from twat_genai.backends.fal.catalog import MODELS

QUEUE_URL = "https://queue.fal.run"
APP_NAMESPACES = ("workflows", "comfy")
RUNNING = ("IN_QUEUE", "IN_PROGRESS")


def auth_headers() -> dict[str, str]:
    """Return the authorization header for the queue."""
    return {"Authorization": f"Key {_io.api_key('FAL_KEY')}"}


def submit(operation: Operation, endpoint: str, payload: dict[str, Any]) -> str:
    """Queue one paid job and return its operation, endpoint and request ID."""
    answer = _http.submit_json(f"{QUEUE_URL}/{endpoint}", headers=auth_headers(), json=payload)
    if not (request_id := answer.get("request_id")):
        msg = f"fal accepted {endpoint} without returning a request ID; check your fal dashboard. {_io.compact(answer)}"
        raise BackendError(msg)
    return f"{operation}:{endpoint}/{request_id}"


def submit_all(
    operation: Operation, endpoint: str, payloads: Sequence[dict[str, Any]], recovery: _io.Recovery
) -> list[str]:
    """Queue several jobs; if one is refused, report the IDs of those already accepted."""
    job_ids = recovery.job_ids
    for payload in payloads:
        try:
            job_ids.append(submit(operation, endpoint, payload))
        except BackendError as err:
            if not job_ids:
                raise
            msg = f"{err}\nAlready submitted, fetch with query: {','.join(job_ids)}"
            raise BackendError(msg) from err
    return job_ids.copy()


def split_id(job_id: str) -> tuple[Operation, str, str]:
    """Decode an ID. Only legacy IDs need the old endpoint lookup."""
    prefix, _, path = job_id.strip().rpartition(":")
    endpoint, _, request_id = path.rpartition("/")
    parts = endpoint.split("/")
    depth = 3 if parts[0] in APP_NAMESPACES else 2
    if len(parts) < depth or not all([*parts, request_id]) or prefix not in ("", "t2i", "i2i"):
        msg = f"Not a fal job ID: {job_id!r}; expected operation:owner/app/request-id"
        raise BackendError(msg)
    if prefix:
        return cast(Operation, prefix), endpoint, request_id
    legacy = {model.endpoint: model.operation for model in MODELS.values()}
    return legacy.get(endpoint, "i2i"), endpoint, request_id


def job_url(job_id: str) -> str:
    """Rebuild a job's URL. fal keeps jobs under ``owner/app``, without the endpoint's sub-path."""
    _, endpoint, request_id = split_id(job_id)
    parts = endpoint.split("/")
    depth = 3 if parts[0] in APP_NAMESPACES else 2
    return f"{QUEUE_URL}/{'/'.join(parts[:depth])}/requests/{request_id}"


def fetch(job_id: str) -> dict[str, Any] | None:
    """Return a finished job's output, or None while it runs."""
    url, headers = job_url(job_id), auth_headers()
    state = _http.get_json(f"{url}/status", headers=headers, job=True)
    if state.get("status") in RUNNING:
        return None
    if state.get("status") != "COMPLETED" or state.get("error"):
        msg = f"fal reports {state.get('status')}: {state.get('error') or 'no details'}"
        raise BackendError(msg)
    return _http.get_json(url, headers=headers, job=True)


@dataclass
class Collected:
    """The state of several jobs when waiting ended."""

    done: dict[str, dict[str, Any]] = field(default_factory=dict)
    running: list[str] = field(default_factory=list)
    failed: dict[str, BackendError] = field(default_factory=dict)


def collect(job_ids: Sequence[str], timeout: float | None, recovery: _io.Recovery) -> Collected:
    """Wait up to ``timeout`` seconds overall, or fetch once and propagate read errors for query."""
    collected = Collected()
    deadline = time.monotonic() + (timeout or 0)
    for job_id in job_ids:
        try:
            if timeout is None:
                output = fetch(job_id)
            else:
                left = deadline - time.monotonic() if timeout else 0
                output = None if timeout and left <= 0 else _http.poll(partial(fetch, job_id), timeout=left)
        except _http.ReadError:
            raise
        except BackendError as err:
            collected.failed[job_id] = err
            continue
        if output is None:
            collected.running.append(job_id)
        else:
            collected.done[job_id] = output
            recovery.urls.update(url for url in _io.media_items(output) if _io.is_url(url))
    return collected


def upload(data: bytes, mime: str) -> str:
    """Put an input image into fal storage and return its URL. Uploads are free."""
    fal_client = _io.require_extra("fal_client", "fal")
    try:
        return str(fal_client.SyncClient(key=_io.api_key("FAL_KEY")).upload(data, mime))
    except BackendError:
        raise
    except Exception as err:  # the SDK raises its own, httpx and OS errors
        msg = f"Upload to fal failed; nothing was submitted: {err}"
        raise BackendError(msg) from None
